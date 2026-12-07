import json

import pytest

from eval.annotation_queue import generate_visual_queue, validate_queues


def _write_rows(path, rows):
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_generate_visual_queue_keeps_only_included_items_unreviewed(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    output = tmp_path / "visual.jsonl"
    _write_rows(
        manifest,
        [
            {
                "image_id": "img-1",
                "relative_image_path": "paper/a.jpg",
                "original_category": "paper",
                "normalized_category": "paper",
                "inclusion_status": "included",
            },
            {
                "image_id": "img-2",
                "relative_image_path": "broken/b.jpg",
                "original_category": "broken",
                "normalized_category": None,
                "inclusion_status": "excluded",
            },
        ],
    )

    assert generate_visual_queue(manifest, output) == 1
    row = json.loads(output.read_text(encoding="utf-8"))
    assert row["image_id"] == "img-1"
    assert row["annotation_status"] == "pending"
    assert row["reviewed_visual_category"] is None
    with pytest.raises(FileExistsError, match="--replace"):
        generate_visual_queue(manifest, output)


def test_validate_annotation_queues_reports_separate_unreviewed_schemas(tmp_path):
    municipal = tmp_path / "municipal.jsonl"
    retrieval = tmp_path / "retrieval.jsonl"
    visual = tmp_path / "visual.jsonl"
    _write_rows(
        municipal,
        [
            {
                "case_id": "bonn-paper",
                "coverage_topic": "paper",
                "city": "bonn",
                "annotation_status": "pending",
            }
        ],
    )
    _write_rows(
        retrieval,
        [{"case_id": "retrieval-paper", "city": "bonn", "annotation_status": "pending"}],
    )
    _write_rows(
        visual,
        [
            {
                "image_id": "img-1",
                "relative_image_path": "paper/a.jpg",
                "source_folder_category": "paper",
                "source_folder_normalized_category": "paper",
            }
        ],
    )

    report = validate_queues(
        municipal_path=municipal,
        retrieval_path=retrieval,
        visual_path=visual,
    )
    assert report["municipal"]["annotation_status_counts"] == {"pending": 1}
    assert report["retrieval"]["reviewer_status_counts"] == {"pending": 1}
    assert report["visual"]["row_count"] == 1


def test_disputed_visual_review_must_preserve_conflicting_votes():
    from pydantic import ValidationError

    from eval.annotation_models import VisualReview

    with pytest.raises(ValidationError, match="conflicting reviewer votes"):
        VisualReview(
            image_id="img-1",
            relative_image_path="paper/a.jpg",
            annotation_status="disputed",
            reviewer_status="disputed",
            reviewer_ids=["r1", "r2"],
            reviewer_category_votes={"r1": "paper", "r2": "paper"},
            reviewed_at="2026-12-06",
        )
