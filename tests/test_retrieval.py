import sys
from types import ModuleType, SimpleNamespace
from pathlib import Path

import pytest
from pydantic import ValidationError

from kb.routes import Route
from kb.schema import KnowledgeRecord
import rag.retriever as retriever
from rag.retriever import load_records, search


def test_seed_records_are_city_scoped_and_official():
    records = load_records()
    assert records
    for record in records:
        assert record.verified
        assert record.city in {"duesseldorf", "bonn"}
        assert str(record.source_url).startswith("https://")


def test_identical_query_returns_only_selected_city_records():
    for city in ("duesseldorf", "bonn"):
        hits = search("paper cardboard", city, limit=5)
        assert hits
        assert all(hit["record"].city == city for hit in hits)
        assert hits[0]["record"].route == Route.PAPER_CARDBOARD


def test_city_specific_battery_retrieval():
    for city in ("duesseldorf", "bonn"):
        hits = search("battery", city, limit=5)
        assert hits
        assert all(hit["record"].city == city for hit in hits)
        assert hits[0]["record"].route == Route.HAZARDOUS_WASTE


def test_bonn_organic_and_bulky_records_are_city_specific():
    organic = search("apple peel", "bonn", limit=3)
    bulky = search("mattress furniture", "bonn", limit=3)
    assert organic and organic[0]["record"].route == Route.ORGANIC_WASTE
    assert bulky and bulky[0]["record"].route == Route.BULKY_WASTE
    assert all(hit["record"].city == "bonn" for hit in organic + bulky)


def test_unknown_query_does_not_match_unrelated_records():
    assert search("quantum flux widget", "bonn") == []


def test_unverified_records_never_become_retrieval_evidence(monkeypatch):
    paper = next(record for record in load_records() if record.doc_id == "bonn-paper")
    unverified = paper.model_copy(update={"verified": False})
    monkeypatch.setattr(retriever, "load_records", lambda: [unverified])
    assert retriever._lexical_search("paper", "bonn", 5) == []


def test_source_url_from_other_city_is_rejected():
    with pytest.raises(ValidationError, match="not allowlisted"):
        KnowledgeRecord(
            doc_id="cross-city-source",
            city="duesseldorf",
            title="Invalid source",
            source_name="bonnorange",
            source_url="https://www.bonnorange.de/service/privatpersonen/abfall-abc/altpapier",
            excerpt="This source belongs to a different municipality.",
            route="paper_cardboard",
            item_terms=["paper"],
            verified=True,
            verified_on="2026-12-06",
        )


def test_qdrant_dense_query_always_applies_exact_city_filter(monkeypatch):
    class MatchValue:
        def __init__(self, value):
            self.value = value

    class FieldCondition:
        def __init__(self, key, match):
            self.key = key
            self.match = match

    class Filter:
        def __init__(self, must):
            self.must = must

    models = ModuleType("qdrant_client.models")
    models.FieldCondition = FieldCondition
    models.Filter = Filter
    models.MatchValue = MatchValue
    qdrant = ModuleType("qdrant_client")
    qdrant.__path__ = []
    http = ModuleType("qdrant_client.http")
    http.__path__ = []
    exceptions = ModuleType("qdrant_client.http.exceptions")

    class ApiException(Exception):
        pass

    exceptions.ApiException = ApiException
    monkeypatch.setitem(sys.modules, "qdrant_client", qdrant)
    monkeypatch.setitem(sys.modules, "qdrant_client.models", models)
    monkeypatch.setitem(sys.modules, "qdrant_client.http", http)
    monkeypatch.setitem(sys.modules, "qdrant_client.http.exceptions", exceptions)
    monkeypatch.setattr(
        retriever,
        "get_settings",
        lambda: SimpleNamespace(
            embedding_model="mock-model",
            qdrant_collection="wastewise",
        ),
    )

    class Vector:
        def tolist(self):
            return [0.1, 0.2]

    monkeypatch.setattr(
        retriever,
        "_get_embedding_model",
        lambda _name: SimpleNamespace(
            encode=lambda _query, normalize_embeddings: Vector()
        ),
    )
    captured = {}

    class Client:
        def query_points(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(points=[])

    monkeypatch.setattr(retriever, "_qdrant_client", lambda: Client())
    retriever._dense_search("paper", "bonn", 4)
    city_filter = captured["query_filter"].must[0]
    assert city_filter.key == "city"
    assert city_filter.match.value == "bonn"


def test_qdrant_failure_falls_back_to_city_scoped_bm25(monkeypatch):
    monkeypatch.setattr(
        retriever,
        "get_settings",
        lambda: SimpleNamespace(
            qdrant_url="configured",
            qdrant_local=False,
            qdrant_collection="wastewise",
            ww_data=Path("data"),
            reranker_model=None,
        ),
    )

    def unavailable(*_args):
        raise RuntimeError("qdrant unavailable")

    monkeypatch.setattr(retriever, "_dense_search", unavailable)
    hits = retriever.search("paper cardboard", "bonn", limit=3)
    assert hits
    assert all(hit["record"].city == "bonn" for hit in hits)
    assert hits[0]["record"].route == Route.PAPER_CARDBOARD


def test_reranker_failure_preserves_bm25_results(monkeypatch):
    monkeypatch.setattr(
        retriever,
        "get_settings",
        lambda: SimpleNamespace(
            qdrant_url=None,
            qdrant_local=False,
            reranker_model="unavailable-model",
            ww_data=Path("data"),
        ),
    )

    def unavailable(*_args):
        raise OSError("reranker weights unavailable")

    monkeypatch.setattr(retriever, "_get_reranker", unavailable)
    hits = retriever.search("battery", "bonn", limit=3)
    assert hits
    assert hits[0]["record"].route == Route.HAZARDOUS_WASTE


def test_hybrid_results_cannot_leak_other_city_records(monkeypatch):
    monkeypatch.setattr(
        retriever,
        "get_settings",
        lambda: SimpleNamespace(
            qdrant_url="configured",
            qdrant_local=False,
            qdrant_collection="wastewise",
            ww_data=Path("data"),
        ),
    )
    monkeypatch.setattr(
        retriever,
        "_dense_search",
        lambda _query, _city, _limit: [
            {"doc_id": "dus-paper-cardboard", "score": 0.99, "rank": 1}
        ],
    )
    hits = retriever.search("paper cardboard", "bonn", limit=3)
    assert hits
    assert all(hit["record"].city == "bonn" for hit in hits)

