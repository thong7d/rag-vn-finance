"""
retrieval.py — Hybrid retrieval for the backend API.
Pipeline: Qdrant Cloud (dense) + BM25 (sparse) → RRF → Cohere Reranker.

Returns list of dicts:
  [{"chunk_id": str, "text": str, "title": str, "url": str, "score": float}, ...]
"""

import re
from typing import Any

import cohere
from qdrant_client import QdrantClient

import sqlite3
import time

from core.config import get_settings
from core.logging import setup_logger
from core.metrics import rag_retrieval_latency_seconds
from services.sqlite_loader import get_sqlite_path
from services.embedding import OpenRouterEmbeddingAPI

logger = setup_logger("RetrievalService")

# ── Module-level singletons (initialized once at startup via init_retrieval()) ──
_qdrant_client: QdrantClient | None = None
_embedding_model: OpenRouterEmbeddingAPI | None = None
_chunk_meta: dict[str, dict] = {}  # chunk_id → {text, title, url}


def tokenize_vi(text: str) -> list[str]:
    """Whitespace-based Vietnamese tokenizer (mirrors pipeline/src/indexing.py)."""
    text = str(text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return [t for t in text.split() if len(t) > 1]


def init_retrieval(chunk_meta: dict[str, dict]):
    """
    Called once at startup (lifespan) to initialize Qdrant client,
    embedding model, and store chunk metadata.

    Args:
        chunk_meta: dict mapping chunk_id → {"text": str, "title": str, "url": str}
    """
    global _qdrant_client, _embedding_model, _chunk_meta

    settings = get_settings()

    logger.info(f"Connecting to Qdrant Cloud: {settings.qdrant_url}")
    _qdrant_client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None,
                                  timeout=10, check_compatibility=False)
    _embedding_model = OpenRouterEmbeddingAPI()
    _chunk_meta = chunk_meta

def close_retrieval() -> None:
    global _qdrant_client, _embedding_model, _chunk_meta
    client, embedding = _qdrant_client, _embedding_model
    _qdrant_client, _embedding_model, _chunk_meta = None, None, {}
    try:
        if client is not None:
            client.close()
    finally:
        if embedding is not None:
            embedding.close()


def _dense_retrieve(query: str, top_k: int) -> list[tuple[str, float]]:
    settings = get_settings()
    collection_name = f"vn_finance_{settings.chunk_strategy}"
    t0 = time.perf_counter()

    query_emb = _embedding_model.encode([query])[0].tolist()

    results = _qdrant_client.query_points(
        collection_name=collection_name,
        query=query_emb,
        limit=top_k,
    )

    rag_retrieval_latency_seconds.labels(type="dense").observe(time.perf_counter() - t0)
    return [(hit.payload["chunk_id"], float(hit.score)) for hit in results.points if "chunk_id" in hit.payload]


def _sparse_retrieve(query: str, top_k: int) -> list[tuple[str, float]]:
    t0 = time.perf_counter()
    db_path = get_sqlite_path()
    tokens = tokenize_vi(query)

    if not tokens:
        return []

    # FTS5 matches using OR to sum up IDF exactly like rank-bm25
    fts_query = " OR ".join(tokens)

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    try:
        # SQLite bm25() returns negative score, lower is better. We negate it to get positive score.
        cur.execute('''
            SELECT chunk_id, -bm25(chunks) AS score
            FROM chunks
            WHERE chunks MATCH ?
            ORDER BY bm25(chunks) ASC
            LIMIT ?
        ''', (fts_query, top_k))

        results = [(row[0], float(row[1])) for row in cur.fetchall()]

        rag_retrieval_latency_seconds.labels(type="sparse").observe(time.perf_counter() - t0)
        return results
    except Exception as e:
        logger.error("Sparse retrieval failed error_type=%s", type(e).__name__)
        return []
    finally:
        conn.close()


def _rrf(
    dense: list[tuple[str, float]],
    sparse: list[tuple[str, float]],
    k: int,
    top_n: int,
) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for rank, (cid, _) in enumerate(dense):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    for rank, (cid, _) in enumerate(sparse):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]


def _rerank(query: str, candidates: list[tuple[str, float]], top_n: int) -> list[tuple[str, float]]:
    settings = get_settings()
    t0 = time.perf_counter()

    docs = [_chunk_meta.get(cid, {}).get("text", "") for cid, _ in candidates]
    valid = [(c, d) for c, d in zip(candidates, docs) if d.strip()]
    if not valid:
        return candidates[:top_n]

    valid_candidates, valid_docs = zip(*valid)
    try:
        with cohere.Client(api_key=settings.cohere_api_key, timeout=settings.provider_timeout_seconds) as co:
            resp = co.rerank(
                model="rerank-multilingual-v3.0",
                query=query, documents=list(valid_docs), top_n=top_n,
                request_options={"max_retries": 0},
            )
        reranked = [(valid_candidates[r.index][0], r.relevance_score) for r in resp.results]
        logger.info(f"Cohere rerank OK — top-{top_n} from {len(candidates)} candidates")

        rag_retrieval_latency_seconds.labels(type="rerank").observe(time.perf_counter() - t0)
        return reranked
    except Exception as e:
        logger.warning("Rerank degraded error_type=%s", type(e).__name__)
        return candidates[:top_n]


def retrieve(query: str) -> list[dict[str, Any]]:
    """
    Full retrieval pipeline: Dense → Sparse → RRF → Cohere Rerank.

    Returns a list of source dicts:
      [{"chunk_id", "text", "title", "url", "score"}, ...]
    """
    settings = get_settings()

    # Step 1+2: Dense + Sparse (parallel semantics, sequential execution)
    dense_results = _dense_retrieve(query, top_k=settings.top_k_hybrid)
    sparse_results = _sparse_retrieve(query, top_k=settings.top_k_hybrid)

    # Step 3: RRF fusion
    fused = _rrf(dense_results, sparse_results, k=settings.rrf_k, top_n=settings.top_k_hybrid)

    # Step 4: Cohere Rerank → top-5
    reranked = _rerank(query, fused, top_n=settings.top_k_rerank)

    # Step 5: Build result dicts
    results = []
    for cid, score in reranked:
        meta = _chunk_meta.get(cid, {})
        text = meta.get("text", "")
        if text.strip():
            results.append({
                "chunk_id": cid,
                "text": text,
                "title": meta.get("title", ""),
                "url": meta.get("url", ""),
                "score": round(score, 4),
            })

    return results


# ── Public step functions (for async pipeline orchestration in ask.py) ────────

def dense_retrieve(query: str, top_k: int) -> list[tuple[str, float]]:
    """Public wrapper — dense vector search via Qdrant + HF embedding."""
    return _dense_retrieve(query, top_k)


def sparse_retrieve(query: str, top_k: int) -> list[tuple[str, float]]:
    """Public wrapper — BM25 keyword search via SQLite FTS5."""
    return _sparse_retrieve(query, top_k)


def fuse_and_rerank(query: str, dense: list, sparse: list) -> list[dict[str, Any]]:
    """
    Public — RRF fusion + Cohere Rerank + build result dicts.
    Called by ask.py after emitting retrieval progress events.
    """
    settings = get_settings()
    fused = _rrf(dense, sparse, k=settings.rrf_k, top_n=settings.top_k_hybrid)
    reranked = _rerank(query, fused, top_n=settings.top_k_rerank)
    results = []
    for cid, score in reranked:
        meta = _chunk_meta.get(cid, {})
        text = meta.get("text", "")
        if text.strip():
            results.append({
                "chunk_id": cid,
                "text": text,
                "title": meta.get("title", ""),
                "url": meta.get("url", ""),
                "score": round(score, 4),
            })
    return results
