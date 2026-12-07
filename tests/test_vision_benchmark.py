import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

import eval.vision_benchmark as benchmark
from eval.prepare_dataset import SUPPORTED_CATEGORIES


def _png() -> bytes:
    output = BytesIO()
    Image.new("RGB", (16, 16), "white").save(output, format="PNG")
    return output.getvalue()


def _jsonl(path: Path, rows):
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_visual_benchmark_uses_test_split_and_emits_full_report(tmp_path, monkeypatch):
    root = tmp_path / "images"
    image_path = root / "paper" / "sample.png"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(_png())
    manifest_path = tmp_path / "manifest.jsonl"
    split_path = tmp_path / "splits.jsonl"
    image_id = "image-paper"
    manifest = {
        "image_id": image_id,
        "relative_image_path": "paper/sample.png",
        "normalized_category": "paper",
        "inclusion_status": "included",
    }
    _jsonl(manifest_path, [manifest])
    _jsonl(
        split_path,
        [
            {
                "image_id": image_id,
                "relative_image_path": "paper/sample.png",
                "normalized_category": "paper",
                "duplicate_group_id": "paper-group",
                "split": "test",
                "random_seed": 17,
            },
            {
                "image_id": "train-image",
                "relative_image_path": "paper/train.png",
                "normalized_category": "paper",
                "duplicate_group_id": "train-group",
                "split": "train",
                "random_seed": 17,
            },
        ],
    )
    monkeypatch.setattr(benchmark, "get_settings", lambda: SimpleNamespace(
        clip_model="mock-siglip",
        clip_revision="mock-revision",
        max_image_bytes=1024 * 1024,
    ))
    monkeypatch.setattr(benchmark, "_load_clip", lambda *_args: (None, None, None, "cpu"))
    monkeypatch.setattr(
        benchmark,
        "rank_image_candidates",
        lambda _image, classes, **_kwargs: [
            {"category": category, "label": prompt, "score": 0.5}
            for category, prompt in sorted(classes, key=lambda candidate: candidate[0] != "paper")
        ],
    )
    monkeypatch.setattr(benchmark, "_memory_megabytes", lambda: None)

    experiment = benchmark.run_visual_benchmark(
        dataset_root=root,
        manifest_path=manifest_path,
        split_path=split_path,
        output_dir=tmp_path / "results",
    )

    assert experiment["split"] == "test"
    assert experiment["split_seed"] == 17
    assert experiment["sample_count"] == 1
    assert tuple(item["category"] for item in experiment["class_prompts"]) == SUPPORTED_CATEGORIES
    assert experiment["metrics"]["top1_accuracy"] == 1
    assert experiment["metrics"]["top3_accuracy"] == 1
    assert (tmp_path / "results" / "confusion_matrix.csv").is_file()
    assert (tmp_path / "results" / "review_queue.jsonl").is_file()
    report = (tmp_path / "results" / "report.md").read_text(encoding="utf-8")
    assert report.startswith("# Zero-shot visual benchmark")


def test_visual_benchmark_has_independent_prompts_for_all_nine_labels():
    categories = [category for category, _ in benchmark.VISION_CLASSES]
    prompts = dict(benchmark.VISION_CLASSES)

    assert tuple(categories) == SUPPORTED_CATEGORIES
    assert "cardboard" in prompts["cardboard"]
    assert "cardboard" not in prompts["paper"]


def test_visual_benchmark_creates_pending_review_rows_for_disagreements(tmp_path, monkeypatch):
    root = tmp_path / "images"
    image_path = root / "paper" / "sample.png"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(_png())
    manifest_path = tmp_path / "manifest.jsonl"
    split_path = tmp_path / "splits.jsonl"
    _jsonl(
        manifest_path,
        [
            {
                "image_id": "paper-sample",
                "relative_image_path": "paper/sample.png",
                "original_category": "paper",
                "normalized_category": "paper",
                "inclusion_status": "included",
            }
        ],
    )
    _jsonl(
        split_path,
        [
            {
                "image_id": "paper-sample",
                "relative_image_path": "paper/sample.png",
                "normalized_category": "paper",
                "duplicate_group_id": "paper-group",
                "split": "test",
                "random_seed": 42,
            }
        ],
    )
    monkeypatch.setattr(benchmark, "get_settings", lambda: SimpleNamespace(
        clip_model="mock-siglip",
        clip_revision="mock-revision",
        max_image_bytes=1024 * 1024,
    ))
    monkeypatch.setattr(benchmark, "_load_clip", lambda *_args: (None, None, None, "cpu"))
    monkeypatch.setattr(
        benchmark,
        "rank_image_candidates",
        lambda _image, classes, **_kwargs: [
            {"category": category, "label": prompt, "score": 0.5}
            for category, prompt in sorted(classes, key=lambda candidate: candidate[0] != "cardboard")
        ],
    )
    monkeypatch.setattr(benchmark, "_memory_megabytes", lambda: None)

    experiment = benchmark.run_visual_benchmark(
        dataset_root=root,
        manifest_path=manifest_path,
        split_path=split_path,
        output_dir=tmp_path / "results",
    )
    review_rows = [
        json.loads(line)
        for line in (tmp_path / "results" / "review_queue.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]

    assert experiment["failure_review_queue_count"] == 1
    assert experiment["most_common_confusions"] == [
        {
            "source_folder_category": "paper",
            "predicted_category": "cardboard",
            "count": 1,
        }
    ]
    assert review_rows[0]["image_id"] == "paper-sample"
    assert review_rows[0]["original_category"] == "paper"
    assert review_rows[0]["model_prediction"] == "cardboard"
    assert review_rows[0]["review_status"] == "pending"
    assert "disagreement" in review_rows[0]["potential_annotation_issue"]


def test_visual_benchmark_rejects_seed_mismatch_before_inference(tmp_path, monkeypatch):
    manifest_path = tmp_path / "manifest.jsonl"
    split_path = tmp_path / "splits.jsonl"
    _jsonl(
        manifest_path,
        [{"image_id": "a", "inclusion_status": "included", "relative_image_path": "paper/a.jpg"}],
    )
    _jsonl(
        split_path,
        [
            {
                "image_id": "a",
                "relative_image_path": "paper/a.jpg",
                "normalized_category": "paper",
                "duplicate_group_id": "g1",
                "split": "test",
                "random_seed": 7,
            }
        ],
    )
    monkeypatch.setattr(
        benchmark,
        "_load_clip",
        lambda *_args: (_ for _ in ()).throw(AssertionError("model must not load")),
    )

    with pytest.raises(ValueError, match="does not match prepared split seed"):
        benchmark.run_visual_benchmark(
            dataset_root=tmp_path,
            manifest_path=manifest_path,
            split_path=split_path,
            output_dir=tmp_path / "results",
            seed=42,
        )
