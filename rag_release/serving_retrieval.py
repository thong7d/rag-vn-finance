"""One manifest-bound retrieval implementation for serving and evaluation adapters."""
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

from rag_release.chunking import Chunk
from rag_release.dense import point_id
from rag_release.dense_resource import VerifiedDenseCollection
from rag_release.manifest import (
    EmbeddingSpec, FrozenModel, ReleaseManifest, RerankerSpec, Sha256, canonical_bytes, canonical_hash,
)
from rag_release.ranking import reciprocal_rank_fusion
from rag_release.retrieval import collect_rank_lists
from rag_release.sparse import VerifiedSparseArtifact


class QueryEncoder(Protocol):
    def __call__(self, query: str, *, spec: EmbeddingSpec): ...


class Reranker(Protocol):
    def __call__(self, question: str, texts: list[str], *, spec: RerankerSpec,
                 top_n: int) -> list[tuple[int, float]]: ...


class Source(FrozenModel):
    release_id: Sha256
    chunk_id: Sha256
    doc_id: str
    text: str
    title: str
    url: str
    published_at: str
    year: int
    score: float
    score_kind: Literal["cohere", "rrf", "dense", "sparse"]


@dataclass(frozen=True)
class RetrievalResult:
    sources: tuple[Source, ...]
    degraded: tuple[str, ...]


def _question(query):
    if not isinstance(query, str) or not query.strip() or len(query) > 4000:
        raise ValueError("Retrieval needs bounded nonempty question text")


@dataclass(frozen=True)
class ReleaseRetriever:
    manifest: ReleaseManifest
    sparse: VerifiedSparseArtifact
    qdrant: VerifiedDenseCollection
    encode_query: QueryEncoder
    rerank: Reranker

    def __post_init__(self):
        if (self.sparse.manifest != self.manifest
                or not isinstance(self.qdrant, VerifiedDenseCollection)
                or self.qdrant.manifest != self.manifest):
            raise ValueError("Retrieval resources belong to different releases")

    def _limit(self, value):
        if type(value) is not int or not 1 <= value <= self.manifest.retrieval.candidates:
            raise ValueError("Retrieval limit exceeds the release configuration")

    def _hydrate(self, identifiers):
        payloads = self.sparse.hydrate(identifiers)
        if set(payloads) != set(identifiers):
            raise ValueError("Retrieval returned unknown release chunk IDs")
        chunks = {cid: Chunk.model_validate_json(canonical_bytes(raw)) for cid, raw in payloads.items()}
        if any(chunk.chunk_id != cid or canonical_hash(
            chunk.model_dump(mode="json", exclude={"chunk_id"}),
        ) != cid for cid, chunk in chunks.items()):
            raise ValueError("Hydrated release content ID mismatch")
        return chunks

    def dense_retrieve(self, query: str, top_k: int) -> list[tuple[str, float]]:
        _question(query)
        self._limit(top_k)
        raw = np.asarray(self.encode_query(query, spec=self.manifest.embedding))
        if (raw.shape != (self.manifest.embedding.dimensions,)
                or not np.issubdtype(raw.dtype, np.number) or np.iscomplexobj(raw)):
            raise ValueError("Invalid query embedding shape or dtype")
        values = raw.astype(np.float64)
        if not np.isfinite(values).all() or not math.isclose(
            float(np.linalg.norm(values)), 1, abs_tol=1e-5, rel_tol=0,
        ):
            raise ValueError("Query embedding must be finite and normalized")
        response = self.qdrant.query_points(
            collection_name=self.manifest.qdrant.collection, query=values.astype(np.float32).tolist(),
            limit=top_k, with_payload=True, with_vectors=False,
        )
        hits = response.points
        identifiers = [(hit.payload or {}).get("chunk_id") for hit in hits]
        if (len(hits) > top_k or any(not isinstance(cid, str) for cid in identifiers)
                or len(set(identifiers)) != len(identifiers)):
            raise ValueError("Invalid dense release ranking")
        chunks = self._hydrate(identifiers)
        for hit, cid in zip(hits, identifiers):
            if (str(hit.id) != point_id(cid) or not math.isfinite(hit.score)
                    or hit.payload != {"chunk_id": cid, "doc_id": chunks[cid].doc_id}):
                raise ValueError("Dense release payload or point identity mismatch")
        return [(cid, float(hit.score)) for cid, hit in zip(identifiers, hits)]

    def sparse_retrieve(self, query: str, top_k: int) -> list[tuple[str, float]]:
        _question(query)
        self._limit(top_k)
        return self.sparse.search(query, limit=top_k)

    def fuse_and_rerank(self, question: str, rank_lists, use_rerank: bool = True) -> RetrievalResult:
        _question(question)
        config = self.manifest.retrieval
        fused = reciprocal_rank_fusion(rank_lists, k=config.rrf_k, limit=config.candidates)
        if not fused:
            return RetrievalResult((), ())
        chunks = self._hydrate([cid for cid, _ in fused])
        top_n = min(config.final_k, len(fused))
        if not use_rerank:
            selected = fused[:top_n]
            sources = tuple(Source(
                release_id=self.manifest.release_id, chunk_id=cid, doc_id=chunks[cid].doc_id,
                text=chunks[cid].text, title=chunks[cid].title, url=chunks[cid].url,
                published_at=chunks[cid].time, year=chunks[cid].year, score=score, score_kind="rrf",
            ) for cid, score in selected)
            return RetrievalResult(sources, ())
        selected, kind, degraded = fused[:top_n], "rrf", ("rerank",)
        try:
            ranking = self.rerank(question, [chunks[cid].text for cid, _ in fused],
                                  spec=self.manifest.reranker, top_n=top_n)
            seen = set()
            if not isinstance(ranking, list) or len(ranking) != top_n:
                raise ValueError("Incomplete reranker response")
            for index, score in ranking:
                if (type(index) is not int or not 0 <= index < len(fused) or index in seen
                        or isinstance(score, bool) or not isinstance(score, (int, float))
                        or not math.isfinite(score) or not 0 <= score <= 1):
                    raise ValueError("Invalid reranker response")
                seen.add(index)
            selected = [(fused[index][0], float(score)) for index, score in ranking]
            kind, degraded = "cohere", ()
        except Exception:
            # Cancellation/GeneratorExit are BaseException and must propagate.
            pass
        sources = tuple(Source(
            release_id=self.manifest.release_id, chunk_id=cid, doc_id=chunks[cid].doc_id,
            text=chunks[cid].text, title=chunks[cid].title, url=chunks[cid].url,
            published_at=chunks[cid].time, year=chunks[cid].year, score=score, score_kind=kind,
        ) for cid, score in selected)
        return RetrievalResult(sources, degraded)

    async def retrieve(
        self,
        question: str,
        queries: list[str],
        *,
        run_sync: Callable,
        variant: Literal["hybrid_rerank", "hybrid_rrf", "dense_only", "sparse_only"] = "hybrid_rerank",
    ) -> RetrievalResult:
        _question(question)
        config = self.manifest.retrieval
        if variant == "dense_only":
            hits = await run_sync(self.dense_retrieve, question, config.candidates)
            top = hits[:config.final_k]
            chunks = await run_sync(self._hydrate, [cid for cid, _ in top])
            sources = tuple(Source(
                release_id=self.manifest.release_id, chunk_id=cid, doc_id=chunks[cid].doc_id,
                text=chunks[cid].text, title=chunks[cid].title, url=chunks[cid].url,
                published_at=chunks[cid].time, year=chunks[cid].year, score=score, score_kind="dense",
            ) for cid, score in top)
            return RetrievalResult(sources, ())
        if variant == "sparse_only":
            hits = await run_sync(self.sparse_retrieve, question, config.candidates)
            top = hits[:config.final_k]
            chunks = await run_sync(self._hydrate, [cid for cid, _ in top])
            sources = tuple(Source(
                release_id=self.manifest.release_id, chunk_id=cid, doc_id=chunks[cid].doc_id,
                text=chunks[cid].text, title=chunks[cid].title, url=chunks[cid].url,
                published_at=chunks[cid].time, year=chunks[cid].year, score=score, score_kind="sparse",
            ) for cid, score in top)
            return RetrievalResult(sources, ())
        batch = await collect_rank_lists(
            queries, dense=self.dense_retrieve, sparse=self.sparse_retrieve,
            candidates=config.candidates, max_subqueries=config.max_subqueries,
            parallel_queries=config.parallel_queries, run_sync=run_sync,
        )
        use_rerank = variant == "hybrid_rerank"
        result = await run_sync(self.fuse_and_rerank, question, batch.rank_lists, use_rerank)
        return RetrievalResult(result.sources, tuple(sorted(set(batch.degraded + result.degraded))))
