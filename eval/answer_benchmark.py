from __future__ import annotations

import argparse
import json
import statistics
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from fastapi.testclient import TestClient

from eval.annotation_models import MunicipalDisposalCase
from eval.metrics import answer_metrics
from eval.prepare_dataset import DATASET_SOURCE, dataset_provenance
from service.app import app
from service.config import get_settings
from service.schemas import AnswerResponse

DEFAULT_CASES = Path("eval/municipal_annotation_queue.jsonl")
DEFAULT_IMAGE_ROOT = Path("data/external/new-dataset-trash-type-v2")
DEFAULT_OUTPUT = Path("eval/results/answers")
LANGUAGES = ("en", "de", "tr")


def load_cases(path: Path) -> list[MunicipalDisposalCase]:
    try:
        rows = [
            MunicipalDisposalCase.model_validate_json(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, ValidationError) as exc:
        raise RuntimeError(f"Unable to load valid municipal cases from {path}.") from exc
    ids = [row.case_id for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Municipal case IDs must be unique.")
    return rows


def _image_path(root: Path, relative_path: str) -> Path:
    root = root.expanduser().resolve()
    path = (root / Path(relative_path)).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Image path escapes dataset root: {relative_path}")
    if not path.is_file():
        raise FileNotFoundError(f"Image does not exist: {relative_path}")
    return path


def _write_text(path: Path, text: str, replace: bool) -> None:
    if path.exists() and not replace:
        raise FileExistsError(f"Refusing to overwrite {path}; pass --replace explicitly.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(path)


def _write_jsonl(path: Path, rows: list[dict[str, Any]], replace: bool) -> None:
    _write_text(
        path,
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        replace,
    )


def run_answer_benchmark(
    *,
    cases_path: Path,
    image_root: Path,
    output_dir: Path,
    languages: tuple[str, ...] = LANGUAGES,
    allow_gemini: bool = False,
    replace: bool = False,
) -> dict[str, Any]:
    if not languages or any(language not in LANGUAGES for language in languages):
        raise ValueError("Select one or more of en, de, and tr.")
    output_names = ("experiment.json", "answers.jsonl", "failures.jsonl", "report.md")
    existing = [output_dir / name for name in output_names if (output_dir / name).exists()]
    if existing and not replace:
        raise FileExistsError(
            f"Answer benchmark output exists ({existing[0]}); pass --replace explicitly."
        )
    cases = load_cases(cases_path)
    adjudicated = [case for case in cases if case.annotation_status == "adjudicated"]
    if not adjudicated:
        raise ValueError(
            "No adjudicated municipal cases are available; no answer metrics were calculated."
        )
    settings = get_settings()
    if settings.answer_use_gemini and not allow_gemini:
        raise RuntimeError(
            "Gemini is enabled in settings; pass --allow-gemini only if a live request and its "
            "possible usage cost are explicitly approved."
        )

    answer_rows: list[dict[str, Any]] = []
    metric_samples: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    latencies: list[float] = []
    request_count = 0
    with TestClient(app) as client:
        for case in adjudicated:
            for language in languages:
                data = {
                    "question": case.object_description or "",
                    "city": case.city,
                    "language": language,
                }
                files = None
                if case.relative_image_path:
                    image_path = _image_path(image_root, case.relative_image_path)
                    files = {
                        "image": (
                            image_path.name,
                            image_path.read_bytes(),
                            "application/octet-stream",
                        )
                    }
                started = time.perf_counter()
                response = client.post("/answer", data=data, files=files)
                elapsed = time.perf_counter() - started
                request_count += 1
                if response.status_code != 200:
                    failures.append(
                        {
                            "case_id": case.case_id,
                            "city": case.city,
                            "language": language,
                            "http_status": response.status_code,
                            "error": response.text,
                        }
                    )
                    continue
                try:
                    actual = AnswerResponse.model_validate(response.json()).model_dump(
                        mode="json"
                    )
                except (ValueError, ValidationError) as exc:
                    failures.append(
                        {
                            "case_id": case.case_id,
                            "city": case.city,
                            "language": language,
                            "http_status": response.status_code,
                            "error": f"Invalid answer response: {exc}",
                        }
                    )
                    continue
                expected = {
                    "route": (
                        case.correct_disposal_route.value
                        if case.correct_disposal_route
                        else None
                    ),
                    "source_url": (
                        str(case.official_source_url)
                        if case.official_source_url
                        else None
                    ),
                    "clarification_required": case.clarification_required,
                    "city": case.city,
                    "language": language,
                }
                metric_samples.append({"expected": expected, "actual": actual})
                answer_rows.append(
                    {
                        "case_id": case.case_id,
                        "city": case.city,
                        "language": language,
                        "expected": expected,
                        "actual": actual,
                        "api_latency_seconds": elapsed,
                    }
                )
                latencies.append(elapsed)
                error_reasons = []
                if actual["route"] != expected["route"]:
                    error_reasons.append("route_mismatch")
                if actual["source_url"] != expected["source_url"]:
                    error_reasons.append("source_mismatch")
                if actual["clarification_needed"] != expected["clarification_required"]:
                    error_reasons.append("clarification_mismatch")
                if actual["language"] != language:
                    error_reasons.append("language_mismatch")
                if any(entry["city"] != case.city for entry in actual["evidence"]):
                    error_reasons.append("cross_city_evidence")
                if error_reasons:
                    failures.append(
                        {
                            "case_id": case.case_id,
                            "city": case.city,
                            "language": language,
                            "expected": expected,
                            "actual": actual,
                            "failure_categories": error_reasons,
                            "reason": "Observed output differs from adjudicated labels; inspect case evidence.",
                        }
                    )

    metrics = answer_metrics(metric_samples)
    metrics_by_city = {
        city: answer_metrics(
            [
                sample
                for sample in metric_samples
                if sample["expected"]["city"] == city
            ]
        )
        for city in ("duesseldorf", "bonn")
    }
    metrics_by_language = {
        language: answer_metrics(
            [
                sample
                for sample in metric_samples
                if sample["expected"]["language"] == language
            ]
        )
        for language in languages
    }
    failure_category_counts = Counter(
        category
        for failure in failures
        for category in failure.get("failure_categories", ["api_or_schema_failure"])
    )
    experiment = {
        "experiment_id": (
            f"answer-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-"
            f"{uuid.uuid4().hex[:8]}"
        ),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "task": "end_to_end_disposal_answer",
        "dataset_source": DATASET_SOURCE,
        "dataset_provenance": dataset_provenance(),
        "annotation_split": "adjudicated municipal cases only",
        "model_name": settings.clip_model,
        "model_revision": settings.clip_revision,
        "retrieval_configuration": (
            "qdrant_hybrid" if settings.qdrant_local or settings.qdrant_url else "bm25"
        ),
        "gemini_enabled": bool(settings.answer_use_gemini),
        "languages": list(languages),
        "adjudicated_case_count": len(adjudicated),
        "request_count": request_count,
        "successful_response_count": len(metric_samples),
        "failed_response_count": request_count - len(metric_samples),
        "metrics_on_successful_responses": metrics,
        "metrics_by_city": metrics_by_city,
        "metrics_by_language": metrics_by_language,
        "failure_category_counts": dict(sorted(failure_category_counts.items())),
        "api_latency_seconds": {
            "sample_count": len(latencies),
            "median": statistics.median(latencies) if latencies else None,
            "p95": sorted(latencies)[
                min(len(latencies) - 1, int(0.95 * len(latencies)))
            ] if latencies else None,
        },
        "limitations": [
            "Only human-adjudicated municipal cases are scored.",
            "Visual material labels are not treated as disposal routes.",
            "Request failures are reported separately and are not silently omitted from failure counts.",
            "Gemini calls require --allow-gemini and an explicit private configuration.",
        ],
    }
    report_lines = [
        "# End-to-end disposal answer benchmark",
        "",
        f"- Experiment: `{experiment['experiment_id']}`",
        f"- Adjudicated cases: {len(adjudicated)}",
        f"- Requested API calls: {request_count}; successful: {len(metric_samples)}; failed: {request_count - len(metric_samples)}",
        f"- Languages: {', '.join(languages)}",
        f"- Gemini enabled: {experiment['gemini_enabled']}",
        "",
        "Metrics below use successful API responses; request failures are reported separately and must be considered when interpreting the results.",
        "",
        "```json",
        json.dumps(metrics, indent=2, ensure_ascii=False),
        "```",
        "",
        f"API latency median/p95 ({len(latencies)} successful requests): "
        f"{experiment['api_latency_seconds']['median']} / {experiment['api_latency_seconds']['p95']} seconds.",
        "",
        "Failure records contain observed mismatches only; causes require human review.",
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_text(
        output_dir / "experiment.json",
        json.dumps(experiment, indent=2, ensure_ascii=False) + "\n",
        replace,
    )
    _write_jsonl(output_dir / "answers.jsonl", answer_rows, replace)
    _write_jsonl(output_dir / "failures.jsonl", failures, replace)
    _write_text(output_dir / "report.md", "\n".join(report_lines) + "\n", replace)
    return experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate API answers on adjudicated municipal disposal cases."
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--languages", nargs="+", choices=LANGUAGES, default=list(LANGUAGES))
    parser.add_argument(
        "--allow-gemini",
        action="store_true",
        help="Permit live Gemini calls if ANSWER_USE_GEMINI is enabled; may incur usage.",
    )
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    experiment = run_answer_benchmark(
        cases_path=args.cases,
        image_root=args.image_root,
        output_dir=args.output,
        languages=tuple(args.languages),
        allow_gemini=args.allow_gemini,
        replace=args.replace,
    )
    print(json.dumps(experiment["metrics_on_successful_responses"], indent=2))


if __name__ == "__main__":
    main()
