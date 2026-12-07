from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from eval.prepare_dataset import DATASET_SOURCE, dataset_provenance
from eval.vision_benchmark import _image_path, _read_jsonl
from service.app import app
from service.config import get_settings
import vision.clip_model as clip_model

DEFAULT_DATASET_ROOT = Path("data/external/new-dataset-trash-type-v2")
DEFAULT_MANIFEST = Path("data/processed/local-unverified-dataset/manifest.jsonl")
DEFAULT_SPLITS = Path("data/processed/local-unverified-dataset/splits.jsonl")
DEFAULT_OUTPUT = Path("eval/results/performance")


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, math.ceil(percentile * len(ordered)) - 1))]


def _memory_snapshot() -> dict[str, float | None]:
    try:
        import psutil
    except ImportError:
        return {"rss_mb": None, "peak_working_set_mb": None}
    memory = psutil.Process().memory_info()
    peak_working_set = getattr(memory, "peak_wset", None)
    return {
        "rss_mb": memory.rss / (1024 * 1024),
        "peak_working_set_mb": (
            peak_working_set / (1024 * 1024) if peak_working_set is not None else None
        ),
    }


def _select_test_rows(
    split_rows: list[dict[str, Any]],
    limit: int,
    seed: int,
) -> list[dict[str, Any]]:
    if limit < 1:
        raise ValueError("limit must be positive.")
    by_category: dict[str, list[dict[str, Any]]] = {}
    for row in split_rows:
        if row.get("split") == "test":
            by_category.setdefault(row["normalized_category"], []).append(row)
    randomizer = random.Random(seed)
    for rows in by_category.values():
        randomizer.shuffle(rows)
    selected: list[dict[str, Any]] = []
    categories = sorted(by_category)
    while len(selected) < limit and any(by_category.values()):
        for category in categories:
            if by_category[category] and len(selected) < limit:
                selected.append(by_category[category].pop())
    return selected


def _write_output(path: Path, payload: Any, replace: bool) -> None:
    if path.exists() and not replace:
        raise FileExistsError(f"Refusing to overwrite {path}; pass --replace explicitly.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_performance_profile(
    *,
    dataset_root: Path,
    manifest_path: Path,
    split_path: Path,
    output_path: Path,
    limit: int = 12,
    repeats: int = 2,
    seed: int = 42,
    replace: bool = False,
) -> dict[str, Any]:
    if output_path.exists() and not replace:
        raise FileExistsError(f"Refusing to overwrite {output_path}; pass --replace explicitly.")
    if repeats < 1:
        raise ValueError("repeats must be at least one.")
    settings = get_settings()
    if settings.answer_use_gemini:
        raise RuntimeError(
            "Performance profiling never calls Gemini; disable ANSWER_USE_GEMINI first."
        )
    manifest = {row["image_id"]: row for row in _read_jsonl(manifest_path)}
    split_rows = _read_jsonl(split_path)
    selected = _select_test_rows(split_rows, limit, seed)
    if not selected:
        raise ValueError("No test-split images are available for performance profiling.")
    for row in selected:
        item = manifest.get(row["image_id"])
        if item is None or item.get("inclusion_status") != "included":
            raise ValueError(f"Test image lacks an included manifest row: {row['image_id']}")

    model_was_loaded = clip_model._LOADED_MODEL_KEY == (
        settings.clip_model,
        settings.clip_revision,
    )
    memory_before = _memory_snapshot()
    model_load_started = time.perf_counter()
    _, _, _, device = clip_model._load_clip(settings.clip_model, settings.clip_revision)
    model_load_seconds = time.perf_counter() - model_load_started
    model_memory = _memory_snapshot()
    health_started = time.perf_counter()
    timings: dict[str, list[float]] = {
        "preprocessing_seconds": [],
        "classify_api_seconds": [],
        "retrieve_api_seconds": [],
        "answer_api_seconds": [],
    }
    request_rows: list[dict[str, Any]] = []

    with TestClient(app) as client:
        health = client.get("/health")
        if health.status_code != 200:
            raise RuntimeError(f"Health endpoint failed during profile: HTTP {health.status_code}")
        health_seconds = time.perf_counter() - health_started
        for index, row in enumerate(selected):
            manifest_row = manifest[row["image_id"]]
            image_path = _image_path(dataset_root, row["relative_image_path"])
            image_bytes = image_path.read_bytes()
            started = time.perf_counter()
            clip_model.decode_image(image_bytes, settings.max_image_bytes)
            preprocessing_seconds = time.perf_counter() - started
            timings["preprocessing_seconds"].append(preprocessing_seconds)
            for repeat in range(repeats):
                city = "duesseldorf" if (index + repeat) % 2 == 0 else "bonn"
                language = ("en", "de", "tr")[(index + repeat) % 3]
                classify_started = time.perf_counter()
                classify_response = client.post(
                    "/classify",
                    files={"image": (image_path.name, image_bytes, "application/octet-stream")},
                )
                classify_seconds = time.perf_counter() - classify_started
                if classify_response.status_code != 200:
                    raise RuntimeError(
                        f"/classify failed for {row['image_id']}: "
                        f"HTTP {classify_response.status_code} {classify_response.text}"
                    )
                candidate_payload = classify_response.json()
                if not candidate_payload.get("candidates"):
                    raise RuntimeError(f"/classify returned no candidates for {row['image_id']}.")
                query = candidate_payload["candidates"][0]["label"]

                retrieve_started = time.perf_counter()
                retrieve_response = client.post(
                    "/retrieve",
                    json={"query": query, "city": city, "limit": 5},
                )
                retrieve_seconds = time.perf_counter() - retrieve_started
                if retrieve_response.status_code != 200:
                    raise RuntimeError(
                        f"/retrieve failed for {row['image_id']}: "
                        f"HTTP {retrieve_response.status_code} {retrieve_response.text}"
                    )

                answer_started = time.perf_counter()
                answer_response = client.post(
                    "/answer",
                    data={"question": "", "city": city, "language": language},
                    files={"image": (image_path.name, image_bytes, "application/octet-stream")},
                )
                answer_seconds = time.perf_counter() - answer_started
                if answer_response.status_code != 200:
                    raise RuntimeError(
                        f"/answer failed for {row['image_id']}: "
                        f"HTTP {answer_response.status_code} {answer_response.text}"
                    )
                answer = answer_response.json()
                timings["classify_api_seconds"].append(classify_seconds)
                timings["retrieve_api_seconds"].append(retrieve_seconds)
                timings["answer_api_seconds"].append(answer_seconds)
                request_rows.append(
                    {
                        "image_id": row["image_id"],
                        "city": city,
                        "language": language,
                        "repeat": repeat + 1,
                        "source_category": row["normalized_category"],
                        "classify_api_seconds": classify_seconds,
                        "retrieve_api_seconds": retrieve_seconds,
                        "answer_api_seconds": answer_seconds,
                        "answer_route": answer["route"],
                        "evidence_cities": [hit["city"] for hit in answer["evidence"]],
                    }
                )

    memory_after = _memory_snapshot()
    warm_classify_times = timings["classify_api_seconds"][1:]
    experiment = {
        "experiment_id": (
            f"profile-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-"
            f"{uuid.uuid4().hex[:8]}"
        ),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_source": DATASET_SOURCE,
        "dataset_provenance": dataset_provenance(),
        "split": "test; selected deterministically and used for profiling only",
        "seed": seed,
        "selected_image_count": len(selected),
        "repeat_count_per_image": repeats,
        "api_request_count": len(request_rows) * 3 + 1,
        "model_name": settings.clip_model,
        "model_revision": settings.clip_revision,
        "device": device,
        "model_was_loaded_before_profile": model_was_loaded,
        "model_load_seconds": model_load_seconds,
        "first_inference_after_model_load_seconds": (
            timings["classify_api_seconds"][0]
            if timings["classify_api_seconds"]
            else None
        ),
        "warm_inference_seconds": {
            "sample_count": len(warm_classify_times),
            "median": (
                statistics.median(warm_classify_times) if warm_classify_times else None
            ),
            "p95": _percentile(warm_classify_times, 0.95),
        },
        "health_api_seconds": health_seconds,
        "latency_summaries": {
            name: {
                "sample_count": len(values),
                "median": statistics.median(values) if values else None,
                "p95": _percentile(values, 0.95),
            }
            for name, values in timings.items()
        },
        "memory": {
            "before_model_load": memory_before,
            "after_model_load": model_memory,
            "after_requests": memory_after,
            "note": "RSS is sampled; peak working set is reported only when exposed by psutil.",
        },
        "requests": request_rows,
        "gemini_calls": 0,
        "limitations": [
            "Profile is local to this machine and Python environment.",
            "The same test images are repeated; latency percentiles are not independent observations.",
            "Source-folder labels are not used to evaluate correctness in this profile.",
            "No threshold or prompt tuning is performed.",
        ],
    }
    _write_output(output_path, experiment, replace)
    return experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure local model, preprocessing, retrieval, and API latency on test images."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "profile.json")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    result = run_performance_profile(
        dataset_root=args.dataset_root,
        manifest_path=args.manifest,
        split_path=args.splits,
        output_path=args.output,
        limit=args.limit,
        repeats=args.repeats,
        seed=args.seed,
        replace=args.replace,
    )
    print(json.dumps(result["latency_summaries"], indent=2))


if __name__ == "__main__":
    main()
