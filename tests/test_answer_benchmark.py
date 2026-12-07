import json
from types import SimpleNamespace

import pytest

import eval.answer_benchmark as benchmark


def test_answer_benchmark_requires_explicit_approval_for_gemini(tmp_path, monkeypatch):
    case = {
        "case_id": "bonn-case-1",
        "image_id": "photo-1",
        "relative_image_path": None,
        "coverage_topic": "organic",
        "object_description": "Banana peel",
        "visible_materials_components": ["food waste"],
        "city": "bonn",
        "correct_disposal_route": "organic_waste",
        "clarification_required": False,
        "clarification_question": None,
        "reviewer_proposals": [
            {
                "reviewer_id": "reviewer-1",
                "object_description": "Banana peel",
                "visible_materials_components": ["food waste"],
                "correct_disposal_route": "organic_waste",
                "clarification_required": False,
                "official_source_url": "https://www.bonnorange.de/service/privatpersonen/abfall-abc",
                "supporting_evidence": "Official source evidence",
            }
        ],
        "official_source_url": "https://www.bonnorange.de/service/privatpersonen/abfall-abc",
        "supporting_evidence": "Official source evidence",
        "annotation_status": "adjudicated",
        "reviewer_status": "reviewed",
        "reviewer_ids": ["reviewer-1"],
        "reviewed_at": "2026-12-05",
        "adjudication_status": "adjudicated",
        "adjudicator_id": "adjudicator",
        "adjudicated_at": "2026-12-06",
        "exclusion_reason": None,
    }
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text(json.dumps(case) + "\n", encoding="utf-8")
    monkeypatch.setattr(benchmark, "get_settings", lambda: SimpleNamespace(answer_use_gemini=True))

    with pytest.raises(RuntimeError, match="explicitly approved"):
        benchmark.run_answer_benchmark(
            cases_path=cases_path,
            image_root=tmp_path,
            output_dir=tmp_path / "results",
        )


def test_answer_benchmark_does_not_score_pending_cases(tmp_path, monkeypatch):
    pending = {
        "case_id": "bonn-pending",
        "city": "bonn",
        "coverage_topic": "organic",
        "annotation_status": "pending",
        "reviewer_status": "pending",
        "adjudication_status": "pending",
    }
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text(json.dumps(pending) + "\n", encoding="utf-8")
    monkeypatch.setattr(benchmark, "get_settings", lambda: SimpleNamespace(answer_use_gemini=False))

    with pytest.raises(ValueError, match="No adjudicated municipal cases"):
        benchmark.run_answer_benchmark(
            cases_path=cases_path,
            image_root=tmp_path,
            output_dir=tmp_path / "results",
        )
