import json
import random
import shutil
from pathlib import Path

import pytest
from PIL import Image

from eval.prepare_dataset import (
    DATASET_CANDIDATE_SOURCE_URL,
    SUPPORTED_CATEGORIES,
    build_split_manifest,
    prepare_dataset,
    scan_dataset,
    summarize_dataset,
)


def _image(path: Path, seed: int, image_format: str = "JPEG") -> None:
    randomizer = random.Random(seed)
    image = Image.new("L", (24, 24))
    image.putdata([randomizer.randrange(256) for _ in range(24 * 24)])
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format=image_format)


def test_scanner_records_corruption_formats_and_exact_duplicate(tmp_path):
    root = tmp_path / "source"
    original = root / "paper" / "paper-1.jpg"
    _image(original, 1)
    duplicate = root / "paper" / "nested" / "paper-copy.jpg"
    duplicate.parent.mkdir(parents=True)
    shutil.copyfile(original, duplicate)
    _image(root / "plastic" / "plastic-1.jpg", 2)
    _image(root / "other" / "unmapped.jpg", 3)
    _image(root / "paper" / "unsupported.bmp", 4, "BMP")
    (root / "paper" / "broken.jpg").write_bytes(b"not an image")
    (root / "paper" / "notes.txt").write_text("not an image", encoding="utf-8")

    records = scan_dataset(root)
    by_path = {record["relative_image_path"]: record for record in records}
    assert len(records) == 6
    assert by_path["paper/paper-1.jpg"]["inclusion_status"] == "included"
    assert by_path["paper/nested/paper-copy.jpg"]["normalized_category"] == "paper"
    assert {
        by_path["paper/nested/paper-copy.jpg"]["duplicate_status"],
        by_path["paper/paper-1.jpg"]["duplicate_status"],
    } == {"canonical", "exact_duplicate"}
    assert by_path["paper/unsupported.bmp"]["exclusion_reason"] == "unsupported_format:BMP"
    assert by_path["paper/broken.jpg"]["exclusion_reason"] == "unreadable_or_corrupt_image"
    assert by_path["other/unmapped.jpg"]["exclusion_reason"] == "unmapped_source_category"
    assert by_path["paper/paper-1.jpg"]["duplicate_group_id"] == by_path[
        "paper/nested/paper-copy.jpg"
    ]["duplicate_group_id"]
    assert by_path["paper/paper-1.jpg"]["near_duplicate_group_id"] is None


def test_all_nine_source_categories_are_preserved_without_cardboard_mapping(tmp_path):
    root = tmp_path / "source"
    for index, category in enumerate(SUPPORTED_CATEGORIES):
        _image(root / category / f"{category}.png", index, "PNG")

    records = scan_dataset(root)

    assert {record["original_category"] for record in records} == set(SUPPORTED_CATEGORIES)
    assert {record["normalized_category"] for record in records} == set(SUPPORTED_CATEGORIES)
    assert all(record["inclusion_status"] == "included" for record in records)
    assert all(record["dataset_provenance_status"] == "unverified" for record in records)
    assert all(record["dataset_license_status"] == "not_checked" for record in records)
    assert all(record["dataset_license"] is None for record in records)
    assert all(record["dataset_release_version"] is None for record in records)
    assert all(
        record["dataset_source_url"] == DATASET_CANDIDATE_SOURCE_URL for record in records
    )


def test_exact_conflicting_labels_are_reported_but_near_candidates_do_not_group_splits(
    tmp_path,
):
    root = tmp_path / "source"
    duplicate = root / "paper" / "same.png"
    _image(duplicate, 5, "PNG")
    conflict = root / "cardboard" / "same.png"
    conflict.parent.mkdir(parents=True)
    shutil.copyfile(duplicate, conflict)
    near_left = root / "plastic" / "solid-dark.png"
    near_right = root / "plastic" / "solid-light.png"
    near_left.parent.mkdir(parents=True)
    Image.new("RGB", (24, 24), (0, 0, 0)).save(near_left, format="PNG")
    Image.new("RGB", (24, 24), (255, 255, 255)).save(near_right, format="PNG")
    for index in range(12):
        _image(root / "plastic" / f"unique-{index}.jpg", index + 20)

    output = tmp_path / "prepared"
    prepare_dataset(root, output, seed=19)
    manifest = [
        json.loads(line)
        for line in (output / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    split_rows = [
        json.loads(line)
        for line in (output / "splits.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    candidates = [
        json.loads(line)
        for line in (output / "near_duplicate_candidates.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    by_path = {row["relative_image_path"]: row for row in manifest}
    split_by_id = {row["image_id"]: row["split"] for row in split_rows}

    assert by_path["paper/same.png"]["duplicate_group_id"] == by_path[
        "cardboard/same.png"
    ]["duplicate_group_id"]
    assert by_path["paper/same.png"]["normalized_category"] == "paper"
    assert by_path["cardboard/same.png"]["normalized_category"] == "cardboard"
    assert summary["exact_duplicate_groups"][0]["file_sha256"] == by_path[
        "paper/same.png"
    ]["file_sha256"]
    assert summary["exact_duplicate_groups"][0]["conflicting_categories"] is True
    assert split_by_id[by_path["paper/same.png"]["image_id"]] == split_by_id[
        by_path["cardboard/same.png"]["image_id"]
    ]
    assert by_path["plastic/solid-dark.png"]["near_duplicate_group_id"] == by_path[
        "plastic/solid-light.png"
    ]["near_duplicate_group_id"]
    assert by_path["plastic/solid-dark.png"]["duplicate_group_id"] != by_path[
        "plastic/solid-light.png"
    ]["duplicate_group_id"]
    assert any(
        pair["left_relative_image_path"].endswith("solid-dark.png")
        or pair["right_relative_image_path"].endswith("solid-dark.png")
        for pair in candidates
    )
    assert summary["near_duplicate_policy"]["used_for_split_grouping"] is False
    assert (output / "near_duplicate_candidates.jsonl").is_file()
    chart = (output / "split_distribution.svg").read_text(encoding="utf-8")
    assert "Dataset split distribution by source category" in chart
    assert summary["dataset_provenance"]["license_status"] == "not_checked"
    assert all(
        len({row["split"] for row in split_rows if row["duplicate_group_id"] == group_id})
        == 1
        for group_id in {row["duplicate_group_id"] for row in split_rows}
    )


def test_split_generation_is_reproducible_and_duplicate_groups_do_not_leak(tmp_path):
    root = tmp_path / "source"
    for category, offset in (("paper", 0), ("plastic", 20)):
        for index in range(8):
            _image(root / category / f"{index}.jpg", offset + index)
    duplicate_source = root / "paper" / "0.jpg"
    duplicate_target = root / "paper" / "nested" / "copy.jpg"
    duplicate_target.parent.mkdir(parents=True)
    shutil.copyfile(duplicate_source, duplicate_target)

    records = scan_dataset(root)
    first = build_split_manifest(records, seed=19)
    second = build_split_manifest(records, seed=19)
    assert first == second
    assignments = {}
    for row in first:
        assignments.setdefault(row["duplicate_group_id"], set()).add(row["split"])
    assert all(len(splits) == 1 for splits in assignments.values())
    assert len(first) == 17
    summary = summarize_dataset(records, first, seed=19)
    assert summary["included_images"] == 17
    assert summary["split_sample_counts"]["test"] > 0


def test_prepare_refuses_to_overwrite_manifests_without_explicit_flag(tmp_path):
    root = tmp_path / "source"
    _image(root / "paper" / "sample.jpg", 1)
    output = tmp_path / "prepared"
    prepare_dataset(root, output)
    original_manifest = (output / "manifest.jsonl").read_text(encoding="utf-8")

    with pytest.raises(FileExistsError, match="--replace"):
        prepare_dataset(root, output)
    prepare_dataset(root, output, replace=True)
    assert json.loads((output / "manifest.jsonl").read_text(encoding="utf-8"))["image_id"]
    assert original_manifest == (output / "manifest.jsonl").read_text(encoding="utf-8")
