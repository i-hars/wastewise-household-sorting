from __future__ import annotations

import argparse
import json
import statistics
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from eval.annotation_models import RetrievalEvaluationCase
from eval.metrics import retrieval_metrics
from eval.prepare_dataset import DATASET_SOURCE, dataset_provenance
from eval.vision_benchmark import VISION_CLASSES
from kb.schema import City
from rag.retriever import load_records, search_hybrid, search_lexical
from service.config import get_settings
from vision.clip_model import rank_image_candidates

DEFAULT_CASES = Path("eval/retrieval_annotation_queue.jsonl")
DEFAULT_DATASET_ROOT = Path("data/external/new-dataset-trash-type-v2")
DEFAULT_OUTPUT = Path("eval/results/retrieval")
CONFIGS = ("bm25", "vision_bm25", "hybrid", "hybrid_reranker")


def load_cases(path: Path) -> list[RetrievalEvaluationCase]:
    try:
        rows = [
            RetrievalEvaluationCase.model_validate_json(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, ValidationError) as exc:
        raise RuntimeError(f"Unable to load valid retrieval cases from {path}.") from exc
    ids = [row.case_id for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Retrieval case IDs must be unique.")
    return rows


def _read_gold_docs(case: RetrievalEvaluationCase) -> list[str]:
    by_id = {record.doc_id: record for record in load_records()}
    relevant = set(case.relevant_doc_ids)
    if case.relevant_source_urls:
        url_set = {str(url) for url in case.relevant_source_urls}
        relevant.update(
            record.doc_id
            for record in by_id.values()
            if record.city == case.city and str(record.source_url) in url_set
        )
    if not relevant:
        raise ValueError(f"Retrieval case {case.case_id} has no resolvable relevant documents.")
    for doc_id in relevant:
        record = by_id.get(doc_id)
        if record is None or record.city != case.city or not record.verified:
            raise ValueError(
                f"Gold document {doc_id} is missing, unverified, or belongs to another city."
            )
    return sorted(relevant)


def _fuse_visual_bm25(
    image_bytes: bytes,
    city: City,
    limit: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    candidates = rank_image_candidates(image_bytes, VISION_CLASSES, top_k=3)
    fused: dict[str, float] = defaultdict(float)
    record_by_id: dict[str, Any] = {}
    for candidate_rank, candidate in enumerate(candidates, start=1):
        hits = search_lexical(candidate["label"], city, limit=max(limit * 3, 10))
        for hit in hits:
            record = hit["record"]
            if record.city != city or not record.verified:
                continue
            record_by_id[record.doc_id] = record
            fused[record.doc_id] += 1 / (60 + candidate_rank + hit["rank"])
    ordered = sorted(fused, key=lambda doc_id: (-fused[doc_id], doc_id))[:limit]
    maximum = max((fused[doc_id] for doc_id in ordered), default=1.0)
    results = [
        {
            "record": record_by_id[doc_id],
            "score": round(fused[doc_id] / maximum, 4),
            "rank": rank,
            "lexical_match": True,
        }
        for rank, doc_id in enumerate(ordered, start=1)
    ]
    return results, candidates


def _case_path(root: Path, relative_path: str | None) -> Path:
    if relative_path is None:
        raise ValueError("Visual+BM25 retrieval requires an image path.")
    root = root.expanduser().resolve()
    path = (root / Path(relative_path)).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Image path escapes dataset root: {relative_path}")
    if not path.is_file():
        raise FileNotFoundError(f"Image does not exist: {relative_path}")
    return path


def _as_hit_rows(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "doc_id": hit["record"].doc_id,
            "city": hit["record"].city,
            "source_url": str(hit["record"].source_url),
            "route": hit["record"].route.value,
            "score": hit["score"],
            "rank": hit["rank"],
        }
        for hit in hits
    ]


def _write_json(path: Path, payload: Any, replace: bool) -> None:
    if path.exists() and not replace:
        raise FileExistsError(f"Refusing to overwrite {path}; pass --replace explicitly.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_jsonl(path: Path, rows: list[dict[str, Any]], replace: bool) -> None:
    if path.exists() and not replace:
        raise FileExistsError(f"Refusing to overwrite {path}; pass --replace explicitly.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def _write_text(path: Path, text: str, replace: bool) -> None:
    if path.exists() and not replace:
        raise FileExistsError(f"Refusing to overwrite {path}; pass --replace explicitly.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(path)


def run_retrieval_benchmark(
    *,
    cases_path: Path,
    dataset_root: Path,
    output_dir: Path,
    config: str = "all",
    city_filter: City | None = None,
    limit: int = 5,
    replace: bool = False,
) -> dict[str, Any]:
    if config not in {*CONFIGS, "all"}:
        raise ValueError(f"Unknown retrieval configuration: {config}")
    output_names = ("experiment.json", "results.jsonl", "report.md")
    existing = [output_dir / name for name in output_names if (output_dir / name).exists()]
    if existing and not replace:
        raise FileExistsError(
            f"Retrieval output exists ({existing[0]}); pass --replace explicitly."
        )
    rows = load_cases(cases_path)
    if city_filter:
        rows = [case for case in rows if case.city == city_filter]
    adjudicated = [case for case in rows if case.annotation_status == "adjudicated"]
    if not adjudicated:
        raise ValueError(
            "No adjudicated retrieval cases are available; no retrieval metrics were calculated."
        )

    gold_by_case = {case.case_id: _read_gold_docs(case) for case in adjudicated}
    verified_records = {record.doc_id: record for record in load_records()}
    settings = get_settings()
    chosen_configs = CONFIGS if config == "all" else (config,)
    config_results: dict[str, Any] = {}
    result_rows: list[dict[str, Any]] = []

    for selected_config in chosen_configs:
        if selected_config == "hybrid" and not (settings.qdrant_url or settings.qdrant_local):
            config_results[selected_config] = {
                "status": "unavailable",
                "reason": "QDRANT_URL/QDRANT_LOCAL is not configured.",
            }
            continue
        if selected_config == "hybrid_reranker":
            if not (settings.qdrant_url or settings.qdrant_local):
                config_results[selected_config] = {
                    "status": "unavailable",
                    "reason": "QDRANT_URL/QDRANT_LOCAL is not configured.",
                }
                continue
            if not settings.reranker_model:
                config_results[selected_config] = {
                    "status": "unavailable",
                    "reason": "RERANKER_MODEL is not configured.",
                }
                continue

        visual_cases = (
            [case for case in adjudicated if case.image_path]
            if selected_config == "vision_bm25"
            else adjudicated
        )
        if not visual_cases:
            config_results[selected_config] = {
                "status": "unavailable",
                "reason": "No adjudicated cases include image paths.",
            }
            continue

        retrieved_by_case: dict[str, list[dict[str, Any]]] = {}
        candidate_outputs: dict[str, Any] = {}
        durations: list[float] = []
        failure: str | None = None
        for case in visual_cases:
            started = time.perf_counter()
            try:
                if selected_config == "bm25":
                    hits = search_lexical(case.query or "", case.city, limit)
                elif selected_config == "vision_bm25":
                    image_path = _case_path(dataset_root, case.image_path)
                    hits, candidates = _fuse_visual_bm25(image_path.read_bytes(), case.city, limit)
                    candidate_outputs[case.case_id] = candidates
                elif selected_config == "hybrid":
                    hits = search_hybrid(case.query or "", case.city, limit)
                else:
                    hits = search_hybrid(
                        case.query or "",
                        case.city,
                        limit,
                        reranker_model=settings.reranker_model,
                    )
                retrieved_by_case[case.case_id] = _as_hit_rows(hits)
            except (ImportError, OSError, RuntimeError, ValueError, TimeoutError, ConnectionError) as exc:
                failure = f"{type(exc).__name__}: {exc}"
                break
            durations.append(time.perf_counter() - started)

        if failure is not None:
            config_results[selected_config] = {
                "status": "unavailable",
                "reason": failure,
            }
            continue

        metric_cases = [
            {
                "case_id": case.case_id,
                "city": case.city,
                "relevant_doc_ids": gold_by_case[case.case_id],
                "relevant_source_urls": sorted(
                    {
                        str(source_url)
                        for source_url in case.relevant_source_urls
                    }
                    | {
                        str(verified_records[doc_id].source_url)
                        for doc_id in gold_by_case[case.case_id]
                    }
                ),
            }
            for case in visual_cases
        ]
        metrics = retrieval_metrics(metric_cases, retrieved_by_case)
        for case in visual_cases:
            result_rows.append(
                {
                    "config": selected_config,
                    "case_id": case.case_id,
                    "city": case.city,
                    "query": case.query,
                    "relevant_doc_ids": gold_by_case[case.case_id],
                    "retrieved": retrieved_by_case[case.case_id],
                    "vision_candidates": candidate_outputs.get(case.case_id),
                }
            )
        config_results[selected_config] = {
            "status": "completed",
            "sample_count": len(visual_cases),
            "by_city": {
                city: retrieval_metrics(
                    [case for case in metric_cases if case["city"] == city],
                    {
                        case_id: hits
                        for case_id, hits in retrieved_by_case.items()
                        if next(
                            item["city"]
                            for item in metric_cases
                            if item["case_id"] == case_id
                        ) == city
                    },
                )
                for city in ("duesseldorf", "bonn")
                if any(case["city"] == city for case in metric_cases)
            },
            "overall": metrics,
            "retrieval_latency_seconds": {
                "median": statistics.median(durations) if durations else None,
                "sample_count": len(durations),
            },
            "reranker_model": settings.reranker_model if selected_config == "hybrid_reranker" else None,
        }

    experiment = {
        "experiment_id": (
            f"retrieval-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-"
            f"{uuid.uuid4().hex[:8]}"
        ),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_source": DATASET_SOURCE,
        "dataset_provenance": dataset_provenance(),
        "split": "adjudicated human retrieval cases",
        "seed": None,
        "requested_config": config,
        "case_count_adjudicated": len(adjudicated),
        "city_filter": city_filter,
        "embedding_model": settings.embedding_model,
        "qdrant_collection": settings.qdrant_collection,
        "configuration_results": config_results,
        "gemini_generation": {
            "status": "not_a_retrieval_configuration",
            "note": "Gemini affects answer phrasing, not retrieval ranking.",
        },
        "limitations": [
            "Only adjudicated human relevance judgments are used.",
            "Visual+BM25 uses the image and does not infer a disposal route.",
            "City filtering is evaluated against the city explicitly stored in every returned record.",
            "Gemini is not called by this retrieval benchmark.",
        ],
    }
    report_lines = [
        "# RAG retrieval benchmark",
        "",
        f"- Experiment: `{experiment['experiment_id']}`",
        f"- Adjudicated query cases: {len(adjudicated)}",
        "- Visual labels are never interpreted as disposal routes.",
        "",
        "| Configuration | Status | Cases | Recall@1 | Recall@3 | Recall@5 | MRR | Cross-city results |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for config_name, result in config_results.items():
        overall = result.get("overall", {})
        report_lines.append(
            f"| {config_name} | {result['status']} | {result.get('sample_count', 0)} | "
            f"{overall.get('recall_at_k', {}).get('1', 'n/a')} | "
            f"{overall.get('recall_at_k', {}).get('3', 'n/a')} | "
            f"{overall.get('recall_at_k', {}).get('5', 'n/a')} | "
            f"{overall.get('mean_reciprocal_rank', 'n/a')} | "
            f"{overall.get('cross_city_contamination_count', 'n/a')} |"
        )
        if result.get("reason"):
            report_lines.append(f"\n`{config_name}` unavailable: {result['reason']}\n")
    report_lines.extend(
        [
            "",
            "BM25, image-candidate BM25, hybrid Qdrant+BM25, and optional reranked hybrid are measured separately. Unconfigured services are marked unavailable, not replaced by another configuration. S4/Gemini is generation-only and is not included in retrieval metrics.",
        ]
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "experiment.json", experiment, replace)
    _write_jsonl(output_dir / "results.jsonl", result_rows, replace)
    _write_text(output_dir / "report.md", "\n".join(report_lines) + "\n", replace)
    return experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark RAG against adjudicated queries.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--config", choices=(*CONFIGS, "all"), default="all")
    parser.add_argument("--city", choices=("bonn", "duesseldorf"))
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    experiment = run_retrieval_benchmark(
        cases_path=args.cases,
        dataset_root=args.dataset_root,
        output_dir=args.output,
        config=args.config,
        city_filter=args.city,
        limit=args.limit,
        replace=args.replace,
    )
    print(json.dumps(experiment["configuration_results"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
