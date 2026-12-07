from datetime import date

import pytest
from pydantic import ValidationError

from eval.annotation_models import (
    MunicipalDisposalCase,
    RetrievalEvaluationCase,
    VisualReview,
)
from kb.routes import Route


def test_visual_review_keeps_disposal_route_out_of_visual_labels():
    pending = VisualReview(
        image_id="photo-1",
        relative_image_path="paper/photo.jpg",
        source_folder_category="paper",
        source_folder_normalized_category="paper",
    )
    assert pending.annotation_status == "pending"
    assert not hasattr(pending, "correct_disposal_route")

    reviewed = VisualReview(
        image_id="photo-1",
        relative_image_path="paper/photo.jpg",
        source_folder_category="paper",
        source_folder_normalized_category="paper",
        reviewed_visual_category="paper",
        annotation_status="reviewed",
        reviewer_status="reviewed",
        reviewer_ids=["reviewer-1"],
        reviewer_category_votes={"reviewer-1": "paper"},
        reviewed_at=date(2026, 12, 6),
    )
    assert reviewed.reviewed_visual_category == "paper"

    cardboard = VisualReview(
        image_id="photo-cardboard",
        relative_image_path="cardboard/photo.jpg",
        source_folder_category="cardboard",
        source_folder_normalized_category="cardboard",
        reviewed_visual_category="cardboard",
        annotation_status="reviewed",
        reviewer_status="reviewed",
        reviewer_ids=["reviewer-cardboard"],
        reviewer_category_votes={"reviewer-cardboard": "cardboard"},
        reviewed_at=date(2026, 12, 7),
    )
    assert cardboard.reviewed_visual_category == "cardboard"


def test_municipal_annotation_requires_selected_city_source_and_clarification():
    with pytest.raises(ValidationError, match="selected city"):
        MunicipalDisposalCase(
            case_id="bonn-glass-1",
            image_id="photo-1",
            coverage_topic="glass",
            object_description="Drinking glass",
            city="bonn",
            correct_disposal_route=Route.RESIDUAL_WASTE,
            clarification_required=False,
            official_source_url="https://www.awista-kommunal.de/abfall-abc",
            supporting_evidence="Official excerpt",
            annotation_status="reviewed",
            reviewer_status="reviewed",
            reviewer_ids=["r1"],
            reviewed_at=date(2026, 12, 6),
        )

    with pytest.raises(ValidationError, match="unknown route"):
        MunicipalDisposalCase(
            case_id="bonn-glass-2",
            image_id="photo-2",
            coverage_topic="glass",
            object_description="Unidentified glass item",
            city="bonn",
            correct_disposal_route=Route.GLASS,
            clarification_required=True,
            clarification_question="Is this packaging glass?",
            official_source_url="https://www.bonnorange.de/service/privatpersonen/abfall-abc",
            supporting_evidence="Official excerpt",
            reviewer_proposals=[
                {
                    "reviewer_id": "r1",
                    "object_description": "Unidentified glass item",
                    "correct_disposal_route": Route.GLASS,
                    "clarification_required": True,
                    "clarification_question": "Is this packaging glass?",
                    "official_source_url": "https://www.bonnorange.de/service/privatpersonen/abfall-abc",
                    "supporting_evidence": "Official excerpt",
                }
            ],
            annotation_status="reviewed",
            reviewer_status="reviewed",
            reviewer_ids=["r1"],
            reviewed_at=date(2026, 12, 6),
        )


def test_adjudicated_municipal_case_and_pending_retrieval_case_validate():
    case = MunicipalDisposalCase(
        case_id="bonn-banana-1",
        image_id="photo-1",
        relative_image_path="organic/photo.jpg",
        coverage_topic="organic",
        object_description="Banana peel",
        visible_materials_components=["food waste"],
        city="bonn",
        correct_disposal_route=Route.ORGANIC_WASTE,
        clarification_required=False,
        official_source_url="https://www.bonnorange.de/service/privatpersonen/abfall-abc",
        supporting_evidence="Food scraps are accepted in the organic waste collection.",
        annotation_status="adjudicated",
        reviewer_status="reviewed",
        reviewer_ids=["r1", "r2"],
        reviewer_proposals=[
            {
                "reviewer_id": "r1",
                "object_description": "Banana peel",
                "visible_materials_components": ["food waste"],
                "correct_disposal_route": Route.ORGANIC_WASTE,
                "clarification_required": False,
                "official_source_url": "https://www.bonnorange.de/service/privatpersonen/abfall-abc",
                "supporting_evidence": "Food scraps are accepted in organic waste.",
            },
            {
                "reviewer_id": "r2",
                "object_description": "Banana peel",
                "visible_materials_components": ["food waste"],
                "correct_disposal_route": Route.ORGANIC_WASTE,
                "clarification_required": False,
                "official_source_url": "https://www.bonnorange.de/service/privatpersonen/abfall-abc",
                "supporting_evidence": "Food scraps are accepted in organic waste.",
            },
        ],
        reviewed_at=date(2026, 12, 5),
        adjudication_status="adjudicated",
        adjudicator_id="adjudicator",
        adjudicated_at=date(2026, 12, 6),
    )
    assert case.correct_disposal_route == Route.ORGANIC_WASTE

    retrieval = RetrievalEvaluationCase(
        case_id="bonn-organic-query",
        city="bonn",
        coverage_topic="organic",
        annotation_status="pending",
    )
    assert retrieval.relevant_doc_ids == []


def test_disputed_retrieval_case_requires_multiple_reviewers():
    with pytest.raises(ValidationError, match="two reviewers"):
        RetrievalEvaluationCase(
            case_id="bonn-case",
            city="bonn",
            query="glass jar",
            relevant_doc_ids=["bonn-glass"],
            annotation_status="disputed",
            reviewer_status="disputed",
            reviewer_ids=["r1"],
        )


def test_retrieval_adjudication_requires_consistent_reviewer_votes_and_metadata():
    with pytest.raises(ValidationError, match="each reviewer's relevance votes"):
        RetrievalEvaluationCase(
            case_id="bonn-case",
            city="bonn",
            query="glass jar",
            relevant_doc_ids=["bonn-glass"],
            annotation_status="adjudicated",
            reviewer_status="reviewed",
            reviewer_ids=["r1", "r2"],
            reviewed_at=date(2026, 12, 6),
            adjudication_status="adjudicated",
            adjudicator_id="a1",
            adjudicated_at=date(2026, 12, 6),
        )

    with pytest.raises(ValidationError, match="only valid for adjudicated"):
        RetrievalEvaluationCase(
            case_id="pending-case",
            city="bonn",
            annotation_status="pending",
            adjudication_status="adjudicated",
            adjudicator_id="a1",
            adjudicated_at=date(2026, 12, 6),
        )
