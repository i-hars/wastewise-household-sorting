import pytest
from pydantic import ValidationError

from eval.dataset import EvaluationCase, load_cases
from kb.routes import Route


def test_annotation_queue_covers_both_cities_without_invented_labels():
    cases = load_cases()
    assert len(cases) == 22
    assert {case.city for case in cases} == {"duesseldorf", "bonn"}
    assert all(case.annotation_status == "unreviewed" for case in cases)
    assert all(case.image_path is None for case in cases)
    assert all(case.ground_truth_disposal_route is None for case in cases)
    assert all(case.official_source_url is None for case in cases)


def test_unreviewed_case_rejects_ground_truth_labels():
    data = {
        "case_id": "unreviewed-paper",
        "city": "bonn",
        "coverage_topic": "paper_cardboard",
        "image_path": None,
        "waste_item_description": "paper",
        "ground_truth_visual_category": None,
        "ground_truth_disposal_route": Route.PAPER_CARDBOARD,
        "official_source_url": "https://www.bonnorange.de/service/privatpersonen/abfall-abc/altpapier",
        "required_clarification": None,
        "annotation_status": "unreviewed",
        "annotator_id": None,
        "reviewed_at": None,
    }
    with pytest.raises(ValidationError, match="Unreviewed cases"):
        EvaluationCase.model_validate(data)


@pytest.mark.parametrize("image_path", ["../outside.jpg", "C:\\outside.jpg"])
def test_dataset_image_path_must_be_relative_and_contained(image_path):
    with pytest.raises(ValidationError, match="Image paths"):
        EvaluationCase.model_validate(
            {
                "case_id": "unsafe-path",
                "city": "bonn",
                "coverage_topic": "unknown",
                "image_path": image_path,
                "annotation_status": "unreviewed",
            }
        )
