import json
from datetime import date
from types import SimpleNamespace

import pytest

import eval.retrieval_benchmark as benchmark
from eval.annotation_models import RetrievalEvaluationCase
from rag.retriever import load_seed_records


def test_retrieval_benchmark_uses_adjudicated_cases_and_marks_unavailable(
    tmp_path,
    monkeypatch,
):
    record = next(
        item
        for item in load_seed_records()
        if item.city == "bonn" and item.route == "organic_waste"
    )
    case = RetrievalEvaluationCase(
        case_id="bonn-case-1",
        city="bonn",
        coverage_topic="organic",
        query="banana peel",
        relevant_doc_ids=[record.doc_id],
        reviewer_relevance_votes={"r1": [record.doc_id], "r2": [record.doc_id]},
        annotation_status="adjudicated",
        reviewer_status="reviewed",
        reviewer_ids=["r1", "r2"],
        reviewed_at=date(2026, 12, 6),
        adjudication_status="adjudicated",
        adjudicator_id="a1",
        adjudicated_at=date(2026, 12, 6),
    )
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text(case.model_dump_json() + "\n", encoding="utf-8")
    monkeypatch.setattr(benchmark, "load_records", lambda: [record])
    monkeypatch.setattr(
        benchmark,
        "search_lexical",
        lambda _query, _city, _limit: [
            {"record": record, "score": 1.0, "rank": 1, "lexical_match": True}
        ],
    )
    monkeypatch.setattr(
        benchmark,
        "get_settings",
        lambda: SimpleNamespace(
            qdrant_url=None,
            qdrant_local=False,
            reranker_model=None,
            embedding_model="test-embedding",
            qdrant_collection="test",
        ),
    )
    output = tmp_path / "results"

    experiment = benchmark.run_retrieval_benchmark(
        cases_path=cases_path,
        dataset_root=tmp_path,
        output_dir=output,
        config="all",
    )

    assert experiment["case_count_adjudicated"] == 1
    results = experiment["configuration_results"]
    assert results["bm25"]["status"] == "completed"
    assert results["bm25"]["by_city"]["bonn"]["recall_at_k"]["1"] == 1
    assert results["vision_bm25"]["status"] == "unavailable"
    assert results["hybrid"]["status"] == "unavailable"
    assert results["hybrid_reranker"]["status"] == "unavailable"
    assert experiment["gemini_generation"]["status"] == "not_a_retrieval_configuration"
    assert (output / "report.md").read_text(encoding="utf-8").startswith("# RAG retrieval benchmark")


def test_retrieval_benchmark_refuses_pending_queue_without_metrics(tmp_path):
    queue_path = tmp_path / "pending.jsonl"
    queue_path.write_text(
        json.dumps(
            {
                "case_id": "pending",
                "city": "bonn",
                "query": None,
                "relevant_doc_ids": [],
                "relevant_source_urls": [],
                "annotation_status": "pending",
                "reviewer_ids": [],
                "reviewed_at": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="No adjudicated retrieval cases"):
        benchmark.run_retrieval_benchmark(
            cases_path=queue_path,
            dataset_root=tmp_path,
            output_dir=tmp_path / "output",
            config="bm25",
        )
