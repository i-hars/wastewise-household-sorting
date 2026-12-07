from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval.metrics import classification_metrics
from eval.prepare_dataset import (
    DATASET_SOURCE,
    DEFAULT_OUTPUT,
    SUPPORTED_CATEGORIES,
    dataset_provenance,
)
from service.config import get_settings
from vision.clip_model import ImageValidationError, VisionUnavailable, _load_clip, decode_image, rank_image_candidates

VISION_CLASSES = (
    ("cardboard", "cardboard boxes and corrugated cardboard waste"),
    ("e-waste", "electronic waste such as devices and appliances"),
    ("glass", "glass bottles and jars"),
    ("metal", "metal items and containers"),
    ("organic", "food scraps and organic waste"),
    ("paper", "paper sheets, newspapers, and office paper waste"),
    ("plastic", "plastic waste and plastic packaging"),
    ("textile", "textile waste such as clothing and shoes"),
    ("trash", "mixed household trash"),
)
DEFAULT_RESULTS = Path("eval/results")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Unable to read valid JSONL from {path}.") from exc
    return rows


def _image_path(root: Path, relative_path: str) -> Path:
    root = root.expanduser().resolve()
    path = (root / Path(relative_path)).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Manifest image path escapes the dataset root: {relative_path}")
    if not path.is_file():
        raise FileNotFoundError(f"Manifest image is missing: {relative_path}")
    return path


def _memory_megabytes() -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process().memory_info().rss / (1024 * 1024)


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


def _write_csv(path: Path, headers: list[str], rows: list[list[Any]], replace: bool) -> None:
    if path.exists() and not replace:
        raise FileExistsError(f"Refusing to overwrite {path}; pass --replace explicitly.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(headers)
        writer.writerows(rows)
    temporary.replace(path)


def _format_metric(value: Any) -> str:
    return "not available" if value is None else f"{value:.4f}"


def run_visual_benchmark(
    *,
    dataset_root: Path,
    manifest_path: Path,
    split_path: Path,
    output_dir: Path,
    seed: int | None = None,
    replace: bool = False,
) -> dict[str, Any]:
    output_dir = output_dir.expanduser()
    output_names = (
        "experiment.json",
        "predictions.jsonl",
        "failures.jsonl",
        "review_queue.jsonl",
        "per_class.csv",
        "confusion_matrix.csv",
        "report.md",
    )
    existing = [output_dir / name for name in output_names if (output_dir / name).exists()]
    if existing and not replace:
        raise FileExistsError(
            f"Benchmark output exists ({existing[0]}); pass --replace after preserving it."
        )

    manifest = {row["image_id"]: row for row in _read_jsonl(manifest_path)}
    split_rows = _read_jsonl(split_path)
    split_seeds = {row.get("random_seed") for row in split_rows}
    if len(split_seeds) != 1 or None in split_seeds:
        raise ValueError("Split manifest must contain exactly one recorded random seed.")
    manifest_seed = next(iter(split_seeds))
    if seed is not None and seed != manifest_seed:
        raise ValueError(
            f"Requested seed {seed} does not match prepared split seed {manifest_seed}."
        )
    test_rows = [row for row in split_rows if row.get("split") == "test"]
    if not test_rows:
        raise ValueError("No held-out test rows found; the visual benchmark did not run.")

    group_splits: dict[str, set[str]] = {}
    for row in split_rows:
        group_splits.setdefault(row["duplicate_group_id"], set()).add(row["split"])
    if any(len(splits) != 1 for splits in group_splits.values()):
        raise ValueError("Split manifest leaks a confirmed exact-duplicate group across splits.")
    for row in test_rows:
        manifest_row = manifest.get(row["image_id"])
        if manifest_row is None or manifest_row["inclusion_status"] != "included":
            raise ValueError(f"Test split row lacks an included manifest entry: {row['image_id']}")
        if manifest_row["relative_image_path"] != row["relative_image_path"]:
            raise ValueError(f"Split/manifest path mismatch for image {row['image_id']}.")
        if row["normalized_category"] not in {category for category, _ in VISION_CLASSES}:
            raise ValueError(f"Unsupported visual category: {row['normalized_category']}")

    settings = get_settings()
    model_load_started = time.perf_counter()
    _, _, _, device = _load_clip(settings.clip_model, settings.clip_revision)
    model_load_seconds = time.perf_counter() - model_load_started
    memory_before = _memory_megabytes()
    predictions: list[dict[str, Any]] = []
    metric_samples: list[dict[str, Any]] = []
    preprocessing_times: list[float] = []
    classification_times: list[float] = []
    failures: list[dict[str, Any]] = []
    review_queue: list[dict[str, Any]] = []
    experiment_started = time.perf_counter()

    for split_row in test_rows:
        image_id = split_row["image_id"]
        record = manifest[image_id]
        path = _image_path(dataset_root, split_row["relative_image_path"])
        actual = split_row["normalized_category"]
        started = time.perf_counter()
        image_bytes = path.read_bytes()
        read_seconds = time.perf_counter() - started
        started = time.perf_counter()
        decode_image(image_bytes, settings.max_image_bytes)
        preprocessing_seconds = time.perf_counter() - started
        started = time.perf_counter()
        error: str | None = None
        try:
            candidates = rank_image_candidates(
                image_bytes,
                VISION_CLASSES,
                top_k=len(VISION_CLASSES),
            )
            ranked = [candidate["category"] for candidate in candidates]
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            candidates = []
            ranked = []
            error = f"{type(exc).__name__}: {exc}"
        classification_seconds = time.perf_counter() - started
        sample = {
            "image_id": image_id,
            "relative_image_path": record["relative_image_path"],
            "actual": actual,
            "ranked": ranked,
        }
        metric_samples.append(sample)
        result = {
            **sample,
            "candidates": candidates,
            "ranking_scores_are_confidence": False,
            "read_seconds": read_seconds,
            "preprocessing_seconds": preprocessing_seconds,
            "classification_seconds_including_preprocessing": classification_seconds,
            "error": error,
        }
        predictions.append(result)
        if error or not ranked or ranked[0] != actual:
            if error:
                potential_issue = "inference_error_requires_human_review"
            elif not ranked:
                potential_issue = "no_prediction_requires_human_review"
            else:
                potential_issue = "source_label_model_disagreement_requires_review"
            failures.append(
                {
                    "image_id": image_id,
                    "relative_image_path": record["relative_image_path"],
                    "expected_source_folder_label": actual,
                    "predicted_top1": ranked[0] if ranked else None,
                    "ranked_categories": ranked,
                    "error": error,
                    "reason": (
                        "inference_error" if error else
                        "no_prediction" if not ranked else
                        "human_inspection_required"
                    ),
                }
            )
            review_queue.append(
                {
                    "image_id": image_id,
                    "relative_image_path": record["relative_image_path"],
                    "original_category": record["original_category"],
                    "source_folder_category": actual,
                    "model_prediction": ranked[0] if ranked else None,
                    "ranked_categories": ranked,
                    "potential_annotation_issue": potential_issue,
                    "review_status": "pending",
                    "ranking_scores_are_confidence": False,
                }
            )
        preprocessing_times.append(preprocessing_seconds)
        classification_times.append(classification_seconds)

    metrics = classification_metrics(metric_samples, list(SUPPORTED_CATEGORIES))
    confusion_pairs = sorted(
        [
            {
                "source_folder_category": actual,
                "predicted_category": predicted,
                "count": count,
            }
            for actual, predictions_by_category in metrics["confusion_matrix"].items()
            for predicted, count in predictions_by_category.items()
            if actual != predicted and count
        ],
        key=lambda pair: (
            -pair["count"],
            pair["source_folder_category"],
            pair["predicted_category"],
        ),
    )
    total_seconds = time.perf_counter() - experiment_started
    memory_after = _memory_megabytes()
    experiment_id = (
        f"siglip-local-unverified-test-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-"
        f"{uuid.uuid4().hex[:8]}"
    )
    experiment = {
        "experiment_id": experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "task": "zero_shot_visual_classification",
        "model_name": settings.clip_model,
        "model_revision": settings.clip_revision,
        "device": device,
        "dataset_source": DATASET_SOURCE,
        "dataset_provenance": dataset_provenance(),
        "split": "test",
        "split_seed": manifest_seed,
        "sample_count": len(test_rows),
        "class_prompts": [
            {"category": category, "prompt": prompt}
            for category, prompt in VISION_CLASSES
        ],
        "metrics": metrics,
        "most_common_confusions": confusion_pairs[:10],
        "failure_review_queue_count": len(review_queue),
        "performance": {
            "model_load_seconds_process_cold": model_load_seconds,
            "first_inference_seconds_included_in_samples": (
                classification_times[0] if classification_times else None
            ),
            "preprocessing_seconds": {
                "median": statistics.median(preprocessing_times) if preprocessing_times else None,
                "p95": sorted(preprocessing_times)[
                    min(len(preprocessing_times) - 1, int(0.95 * len(preprocessing_times)))
                ] if preprocessing_times else None,
            },
            "classification_seconds_including_preprocessing": {
                "median": statistics.median(classification_times) if classification_times else None,
                "p95": sorted(classification_times)[
                    min(len(classification_times) - 1, int(0.95 * len(classification_times)))
                ] if classification_times else None,
            },
            "evaluation_wall_seconds": total_seconds,
            "process_rss_mb_before": memory_before,
            "process_rss_mb_after": memory_after,
            "memory_measurement": "psutil RSS" if memory_before is not None else "psutil unavailable",
        },
        "limitations": [
            "Source-folder labels are not independently human-verified ground truth.",
            "The local dataset source and release version are unverified; license status is not_checked.",
            "No threshold or prompt tuning was performed on the test split.",
            "Scores are normalized cosine ranking values, not calibrated confidence.",
            "Image processing was sequential on the current CPU/GPU environment.",
            "Failure reasons require human image review; this report does not infer them.",
        ],
    }

    per_class = metrics["per_class"]
    _write_jsonl(output_dir / "predictions.jsonl", predictions, replace)
    _write_jsonl(output_dir / "failures.jsonl", failures, replace)
    _write_jsonl(output_dir / "review_queue.jsonl", review_queue, replace)
    _write_csv(
        output_dir / "per_class.csv",
        ["category", "precision", "recall", "f1", "support", "predicted_count"],
        [
            [
                category,
                values["precision"],
                values["recall"],
                values["f1"],
                values["support"],
                values["predicted_count"],
            ]
            for category, values in per_class.items()
        ],
        replace,
    )
    categories = [category for category, _ in VISION_CLASSES]
    _write_csv(
        output_dir / "confusion_matrix.csv",
        ["actual_category", *categories],
        [
            [actual, *(metrics["confusion_matrix"][actual][predicted] for predicted in categories)]
            for actual in categories
        ],
        replace,
    )
    report = "\n".join(
        [
            f"# Zero-shot visual benchmark — {experiment_id}",
            "",
            f"- Model: `{settings.clip_model}` revision `{settings.clip_revision}`",
            f"- Dataset: `{DATASET_SOURCE}`; provenance unverified; held-out **test** split only; n={len(test_rows)}",
            f"- Top-1 accuracy: {_format_metric(metrics['top1_accuracy'])}",
            f"- Top-3 accuracy: {_format_metric(metrics['top3_accuracy'])}",
            f"- Macro F1: {_format_metric(metrics['macro_f1'])}",
            f"- Weighted F1: {_format_metric(metrics['weighted_f1'])}",
            f"- Inference failures: {metrics['failed_inference_count']}",
            f"- Pending human review rows: {len(review_queue)}",
            f"- Model load, process-cold: {model_load_seconds:.3f}s",
            f"- Classification median, warm images: "
            f"{experiment['performance']['classification_seconds_including_preprocessing']['median']:.3f}s",
            "",
            "Source-folder labels have not been independently reviewed and dataset source/release are unverified; license status is not_checked. Similarity scores are ranking scores, not confidence. The review queue flags mismatches only and does not infer failure causes.",
            "",
            "## Per-class results",
            "",
            "| Category | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
            *[
                f"| {category} | {values['precision']:.4f} | {values['recall']:.4f} | "
                f"{values['f1']:.4f} | {values['support']} |"
                for category, values in per_class.items()
            ],
            "",
            "## Most frequent off-diagonal confusions",
            "",
            "| Source-folder label | Predicted category | Count |",
            "|---|---|---:|",
            *(
                [
                    f"| {pair['source_folder_category']} | {pair['predicted_category']} | "
                    f"{pair['count']} |"
                    for pair in confusion_pairs[:10]
                ]
                or ["| None observed |  | 0 |"]
            ),
        ]
    ) + "\n"
    _write_text(output_dir / "experiment.json", json.dumps(experiment, indent=2) + "\n", replace)
    _write_text(output_dir / "report.md", report, replace)
    return experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the pinned SigLIP model only on the prepared held-out test split."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_OUTPUT.parents[1] / "external/new-dataset-trash-type-v2")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_OUTPUT / "manifest.jsonl")
    parser.add_argument("--splits", type=Path, default=DEFAULT_OUTPUT / "splits.jsonl")
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS / "siglip-local-unverified-test")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    experiment = run_visual_benchmark(
        dataset_root=args.dataset_root,
        manifest_path=args.manifest,
        split_path=args.splits,
        output_dir=args.output,
        seed=args.seed,
        replace=args.replace,
    )
    print(json.dumps(experiment["metrics"], indent=2))


if __name__ == "__main__":
    main()
