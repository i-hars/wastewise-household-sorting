from __future__ import annotations

import argparse
import json
import logging
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from kb.schema import City, KnowledgeRecord
from service.config import get_settings

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_SEED_FILE = Path(__file__).resolve().parents[1] / "kb" / "seed_records.json"
_LOGGER = logging.getLogger(__name__)
_BM25_K1 = 1.5
_BM25_B = 0.75


def _read_records(source_file: Path) -> list[KnowledgeRecord]:
    try:
        raw = json.loads(source_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Unable to load knowledge records from {source_file}") from exc
    records = [KnowledgeRecord.model_validate(record) for record in raw]
    doc_ids = [record.doc_id for record in records]
    if len(doc_ids) != len(set(doc_ids)):
        raise RuntimeError(f"Duplicate document IDs found in {source_file}.")
    return records


def load_seed_records() -> list[KnowledgeRecord]:
    return _read_records(_SEED_FILE)


def load_records() -> list[KnowledgeRecord]:
    runtime_file = get_settings().ww_data / "knowledge.json"
    source_file = runtime_file if runtime_file.is_file() else _SEED_FILE
    return _read_records(source_file)


def _normalize(text: str) -> str:
    return " ".join(_TOKEN_RE.findall(text.casefold()))


def _document_tokens(record: KnowledgeRecord) -> list[str]:
    return _normalize(f"{record.title} {' '.join(record.item_terms)}").split()


def _bm25_scores(query: str, records: list[KnowledgeRecord]) -> list[float]:
    query_terms = Counter(_normalize(query).split())
    if not query_terms or not records:
        return [0.0] * len(records)

    documents = [_document_tokens(record) for record in records]
    document_frequencies = Counter(
        term
        for document in documents
        for term in set(document)
    )
    average_length = sum(map(len, documents)) / len(documents)
    scores: list[float] = []
    for record, document in zip(records, documents, strict=True):
        term_frequencies = Counter(document)
        document_length = len(document)
        score = 0.0
        for term, query_frequency in query_terms.items():
            frequency = term_frequencies.get(term, 0)
            if not frequency:
                continue
            document_frequency = document_frequencies[term]
            inverse_frequency = math.log1p(
                (len(records) - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )
            denominator = frequency + _BM25_K1 * (
                1.0 - _BM25_B + _BM25_B * document_length / max(average_length, 1.0)
            )
            score += (
                inverse_frequency
                * frequency
                * (_BM25_K1 + 1.0)
                / denominator
                * query_frequency
            )
        normalized_query = _normalize(query)
        if any(
            f" {_normalize(term)} " in f" {normalized_query} "
            for term in record.item_terms
            if _normalize(term)
        ):
            score += 1.0
        scores.append(score)
    return scores


def _lexical_search(query: str, city: City, limit: int) -> list[dict[str, Any]]:
    if not query.strip():
        return []
    records_by_id = {
        record.doc_id: record
        for record in load_records()
        if record.city == city and record.verified
    }
    records = list(records_by_id.values())
    ranked = [
        (score, record)
        for score, record in zip(_bm25_scores(query, records), records, strict=True)
        if score > 0
    ]
    ranked.sort(key=lambda hit: (-hit[0], hit[1].doc_id))
    max_score = ranked[0][0] if ranked else 1.0
    return [
        {
            "record": record,
            "score": round(score / max_score, 4),
            "rank": rank,
            "lexical_match": True,
        }
        for rank, (score, record) in enumerate(ranked[:limit], start=1)
    ]


@lru_cache(maxsize=1)
def _get_embedding_model(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Qdrant retrieval requires the optional RAG dependencies. "
            "Install with `pip install -e .[rag]`."
        ) from exc
    return SentenceTransformer(model_name)


@lru_cache(maxsize=1)
def _qdrant_client():
    settings = get_settings()
    try:
        from qdrant_client import QdrantClient
    except ImportError as exc:
        raise RuntimeError(
            "Qdrant is configured but qdrant-client is not installed. "
            "Install with `pip install -e .[rag]`."
        ) from exc
    if settings.qdrant_local and not settings.qdrant_url:
        return QdrantClient(path=str(settings.ww_data / "qdrant"))
    if not settings.qdrant_url:
        raise RuntimeError("Set QDRANT_URL or QDRANT_LOCAL=true to use Qdrant.")
    api_key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
    return QdrantClient(url=settings.qdrant_url, api_key=api_key)


def close_qdrant_client() -> None:
    if _qdrant_client.cache_info().currsize:
        _qdrant_client().close()
        _qdrant_client.cache_clear()


def _dense_search(query: str, city: City, limit: int) -> list[dict[str, Any]]:
    settings = get_settings()
    model = _get_embedding_model(settings.embedding_model)
    vector = model.encode(query, normalize_embeddings=True).tolist()
    import httpx

    from qdrant_client.models import FieldCondition, Filter, MatchValue
    from qdrant_client.http.exceptions import ApiException

    client = _qdrant_client()
    try:
        hits = client.query_points(
            collection_name=settings.qdrant_collection,
            query=vector,
            query_filter=Filter(
                must=[FieldCondition(key="city", match=MatchValue(value=city))]
            ),
            limit=limit,
            with_payload=True,
        ).points
    except (ApiException, httpx.HTTPError, OSError, RuntimeError) as exc:
        raise RuntimeError("Qdrant dense search failed.") from exc
    return [
        {
            "doc_id": (hit.payload or {}).get("doc_id", ""),
            "score": float(hit.score),
            "rank": rank,
        }
        for rank, hit in enumerate(hits, start=1)
    ]


@lru_cache(maxsize=1)
def _get_reranker(model_name: str):
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RuntimeError(
            "The configured reranker requires the optional RAG dependencies."
        ) from exc
    return CrossEncoder(model_name)


def _rerank(
    query: str,
    hits: list[dict[str, Any]],
    model_name: str | None,
    limit: int,
) -> list[dict[str, Any]]:
    if not model_name or not hits:
        return hits[:limit]
    model = _get_reranker(model_name)
    pairs = [
        (
            query,
            f"{hit['record'].title}. {'; '.join(hit['record'].item_terms)}. "
            f"{hit['record'].excerpt}",
        )
        for hit in hits
    ]
    scores = model.predict(pairs, show_progress_bar=False)
    reranked = sorted(
        zip(hits, scores, strict=True),
        key=lambda pair: (-float(pair[1]), pair[0]["record"].doc_id),
    )
    maximum = max((float(score) for _, score in reranked), default=1.0)
    minimum = min((float(score) for _, score in reranked), default=0.0)
    span = maximum - minimum
    return [
        {
            "record": hit["record"],
            "score": round((float(score) - minimum) / span, 4) if span else 1.0,
            "rank": rank,
            "lexical_match": hit.get("lexical_match", True),
        }
        for rank, (hit, score) in enumerate(reranked[:limit], start=1)
    ]


def _rerank_or_fallback(
    query: str,
    hits: list[dict[str, Any]],
    model_name: str | None,
    limit: int,
) -> list[dict[str, Any]]:
    try:
        return _rerank(query, hits, model_name, limit)
    except (ImportError, OSError, RuntimeError, ValueError, TimeoutError, ConnectionError) as exc:
        _LOGGER.warning("Optional reranker unavailable; preserving retrieval order: %s", exc)
        return hits[:limit]


def search_lexical(query: str, city: City, limit: int = 5) -> list[dict[str, Any]]:
    """Run verified, exact-city BM25 retrieval without dense search or reranking."""
    return _lexical_search(query, city, limit)


def _hybrid_search(
    query: str,
    city: City,
    limit: int,
    reranker_model: str | None,
) -> list[dict[str, Any]]:
    candidate_limit = max(limit * 3, 10)
    lexical = _lexical_search(query, city, candidate_limit)
    dense = _dense_search(query, city, candidate_limit)
    lexical_ids = {hit["record"].doc_id for hit in lexical}
    by_id = {
        record.doc_id: record
        for record in load_records()
        if record.city == city and record.verified
    }
    fused: dict[str, float] = {}
    for hit in lexical:
        doc_id = hit["record"].doc_id
        fused[doc_id] = fused.get(doc_id, 0.0) + 1 / (60 + hit["rank"])
    for hit in dense:
        if hit["doc_id"] in by_id:
            fused[hit["doc_id"]] = fused.get(hit["doc_id"], 0.0) + 1 / (60 + hit["rank"])
    ordered = sorted(fused, key=lambda doc_id: (-fused[doc_id], doc_id))[:limit]
    max_score = max((fused[doc_id] for doc_id in ordered), default=1.0)
    fused_hits = [
        {
            "record": by_id[doc_id],
            "score": round(fused[doc_id] / max_score, 4),
            "rank": rank,
            "lexical_match": doc_id in lexical_ids,
        }
        for rank, doc_id in enumerate(ordered, start=1)
    ]
    return _rerank_or_fallback(query, fused_hits, reranker_model, limit)


def search_hybrid(
    query: str,
    city: City,
    limit: int = 5,
    reranker_model: str | None = None,
) -> list[dict[str, Any]]:
    """Run Qdrant + BM25 fusion; never silently relabel lexical fallback as hybrid."""
    settings = get_settings()
    if not settings.qdrant_url and not settings.qdrant_local:
        raise RuntimeError("Hybrid retrieval is unavailable: QDRANT_URL/QDRANT_LOCAL is unset.")
    if not reranker_model:
        return _hybrid_search(query, city, limit, None)
    fused = _hybrid_search(query, city, limit, None)
    return _rerank(query, fused, reranker_model, limit)


def search(query: str, city: City, limit: int = 5) -> list[dict[str, Any]]:
    """Return verified records for one city, with lexical fallback if optional retrieval fails."""
    settings = get_settings()
    lexical = _lexical_search(query, city, max(limit * 3, 10))
    reranker_model = getattr(settings, "reranker_model", None)
    if not settings.qdrant_url and not settings.qdrant_local:
        return _rerank_or_fallback(query, lexical, reranker_model, limit)

    try:
        return _hybrid_search(query, city, limit, reranker_model)
    except (
        ImportError,
        RuntimeError,
        OSError,
        ValueError,
        TimeoutError,
        ConnectionError,
    ) as exc:
        _LOGGER.warning(
            "Hybrid retrieval unavailable for city=%s; using BM25 results: %s",
            city,
            exc,
            exc_info=True,
        )
        return _rerank_or_fallback(query, lexical, reranker_model, limit)


def _ensure_collection(client, collection: str, vector_size: int) -> None:
    from qdrant_client.models import Distance, VectorParams

    collections = {item.name for item in client.get_collections().collections}
    if collection not in collections:
        client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )


def build_index() -> int:
    settings = get_settings()
    records = [record for record in load_records() if record.verified]
    if not records:
        raise RuntimeError("No verified knowledge records are available to index.")
    model = _get_embedding_model(settings.embedding_model)
    texts = [f"{item.title}. {'; '.join(item.item_terms)}. {item.excerpt}" for item in records]
    vectors = model.encode(texts, normalize_embeddings=True).tolist()
    get_dimension = getattr(model, "get_embedding_dimension", None)
    if get_dimension is None:
        get_dimension = model.get_sentence_embedding_dimension
    vector_size = get_dimension()
    if not vector_size:
        raise RuntimeError("The configured embedding model did not report its vector size.")

    if settings.qdrant_url:
        client = _qdrant_client()
    else:
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise RuntimeError("Install Qdrant dependencies with `pip install -e .[rag]`.") from exc
        path = settings.ww_data / "qdrant"
        path.mkdir(parents=True, exist_ok=True)
        client = QdrantClient(path=str(path))

    from qdrant_client.models import PointStruct

    _ensure_collection(client, settings.qdrant_collection, vector_size)
    points = [
        PointStruct(
            id=str(uuid5(NAMESPACE_URL, f"wastewise:{record.doc_id}")),
            vector=vector,
            payload={**record.model_dump(mode="json"), "doc_id": record.doc_id},
        )
        for record, vector in zip(records, vectors, strict=True)
    ]
    client.upsert(collection_name=settings.qdrant_collection, points=points, wait=True)
    client.close()
    return len(points)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or inspect the WasteWise knowledge index.")
    parser.add_argument("command", choices=("build", "validate"))
    args = parser.parse_args()
    if args.command == "validate":
        seed = load_seed_records()
        runtime = load_records()
        active = sum(record.verified for record in runtime)
        print(
            f"Validated {len(seed)} seed records and {len(runtime)} runtime records; "
            f"{active} runtime records are verified and retrievable."
        )
        return
    count = build_index()
    print(f"Indexed {count} records in '{get_settings().qdrant_collection}'.")


if __name__ == "__main__":
    main()

