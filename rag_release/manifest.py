"""Content-addressed, immutable release contracts without credentials or mutable aliases."""
import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Commit = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
Name = Annotated[str, StringConstraints(min_length=1, max_length=160, pattern=r"^[A-Za-z0-9][A-Za-z0-9_./:-]*$")]


def canonical_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def canonical_hash(value) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_fingerprint(stage: str, inputs: list[str], config: dict) -> str:
    return canonical_hash({"format": 1, "stage": stage, "inputs": inputs, "config": config})


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True,
                              allow_inf_nan=False, hide_input_in_errors=True)


class CorpusSpec(FrozenModel):
    sha256: Sha256
    document_count: int = Field(gt=0)
    start_year: Literal[2015]
    end_year: Literal[2024]


class ChunkerSpec(FrozenModel):
    strategy: Literal["fixed_size", "sentence_aware", "article_level"]
    revision: Commit
    max_tokens: int = Field(ge=32, le=512)
    overlap_tokens: int = Field(ge=0, le=128)
    tokenizer: Name
    tokenizer_revision: Commit

    @model_validator(mode="after")
    def valid_overlap(self) -> Self:
        if self.overlap_tokens >= self.max_tokens:
            raise ValueError("Overlap must be smaller than the chunk size")
        return self


class EmbeddingSpec(FrozenModel):
    model: Name
    revision: Commit
    dimensions: int = Field(ge=1, le=8192)
    query_prefix: str = Field(min_length=1, max_length=64)
    passage_prefix: str = Field(min_length=1, max_length=64)
    normalized: Literal[True]
    dtype: Literal["float32"]
    batch_size: int = Field(ge=1, le=256)
    max_length: int = Field(ge=32, le=8192)


class SparseSpec(FrozenModel):
    engine: Literal["sqlite-fts5-bm25"]
    tokenizer: Name
    sqlite_tokenizer: Literal["unicode61 remove_diacritics 0"]
    revision: Commit


class PromptSpec(FrozenModel):
    generation_sha256: Sha256
    decomposition_sha256: Sha256
    max_input_bytes: int = Field(ge=20_000, le=48_000)
    max_output_tokens: int = Field(ge=1, le=2048)
    temperature: float = Field(ge=0, le=2)


class ProviderSpec(FrozenModel):
    name: Name
    provider: Literal["google", "mistral", "openrouter"]
    model: Name
    key_env: Literal["GEMINI_API_KEY", "GEMINI_API_KEY_2", "MISTRAL_API_KEY", "OPENROUTER_API_KEY"]
    timeout_seconds: float = Field(gt=0, le=15)


    @model_validator(mode="after")
    def credential_matches_provider(self) -> Self:
        allowed = {
            "google": {"GEMINI_API_KEY", "GEMINI_API_KEY_2"},
            "mistral": {"MISTRAL_API_KEY"},
            "openrouter": {"OPENROUTER_API_KEY"},
        }
        if self.key_env not in allowed[self.provider]:
            raise ValueError("Provider credential belongs to another service")
        return self


class DecompositionSpec(FrozenModel):
    provider: ProviderSpec
    temperature: float = Field(ge=0, le=2)
    max_output_tokens: int = Field(ge=1, le=1024)


class RerankerSpec(FrozenModel):
    provider: Literal["cohere"]
    model: Name
    timeout_seconds: float = Field(gt=0, le=15)


class RetrievalSpec(FrozenModel):
    candidates: int = Field(ge=1, le=100)
    final_k: int = Field(ge=1, le=10)
    rrf_k: int = Field(ge=1, le=1000)
    max_subqueries: int = Field(ge=1, le=3)
    parallel_queries: int = Field(ge=1, le=3)

    @model_validator(mode="after")
    def valid_candidates(self) -> Self:
        if self.final_k > self.candidates:
            raise ValueError("Final retrieval size exceeds the candidate count")
        return self


class HubArtifact(FrozenModel):
    repo_id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")]
    revision: Commit
    filename: str = Field(min_length=1, max_length=240, pattern=r"^[A-Za-z0-9_./-]+$")
    sha256: Sha256
    size_bytes: int = Field(gt=0)

    @field_validator("filename")
    @classmethod
    def relative_path(cls, value):
        if any(part in {"", ".", ".."} for part in value.split("/")):
            raise ValueError("Artifact filename must be a safe relative path")
        return value


class QdrantSpec(FrozenModel):
    distance: Literal["Dot"]
    collection: Annotated[str, StringConstraints(pattern=r"^vn_finance_release_[0-9a-f]{12,64}$")]
    point_count: int = Field(gt=0)
    chunk_ids_sha256: Sha256
    vectors_sha256: Sha256


class BuildSpec(FrozenModel):
    git_commit: Commit
    lock_sha256: Sha256


class ReleasePayload(FrozenModel):
    schema_version: Literal[2]
    corpus: CorpusSpec
    chunker: ChunkerSpec
    embedding: EmbeddingSpec
    sparse: SparseSpec
    prompts: PromptSpec
    decomposition: DecompositionSpec
    providers: tuple[ProviderSpec, ...] = Field(min_length=1, max_length=5)
    reranker: RerankerSpec
    retrieval: RetrievalSpec
    sqlite: HubArtifact
    qdrant: QdrantSpec
    chunk_count: int = Field(gt=0)
    build: BuildSpec

    @model_validator(mode="after")
    def consistent_counts(self) -> Self:
        if self.qdrant.point_count != self.chunk_count:
            raise ValueError("Dense and sparse releases have different counts")
        if len({provider.name for provider in self.providers}) != len(self.providers):
            raise ValueError("Provider attempt names must be unique")
        return self


class ReleaseManifest(ReleasePayload):
    release_id: Sha256

    @classmethod
    def create(cls, **kwargs) -> Self:
        payload = ReleasePayload.model_validate(kwargs).model_dump(mode="json")
        return cls.model_validate({**kwargs, "release_id": canonical_hash(payload)})

    @model_validator(mode="after")
    def verify_identity(self) -> Self:
        if self.release_id != canonical_hash(self.model_dump(mode="json", exclude={"release_id"})):
            raise ValueError("Release manifest identity does not match its contents")
        return self

    @classmethod
    def load(cls, path: str | Path) -> Self:
        path = Path(path)
        if path.stat().st_size > 65536:
            raise ValueError("Oversized release manifest")
        return cls.model_validate_json(path.read_bytes())


def validate_vectors(vectors, *, rows: int, dimensions: int) -> np.ndarray:
    array = np.asarray(vectors)
    if array.shape != (rows, dimensions) or rows < 1 or not np.issubdtype(array.dtype, np.number):
        raise ValueError("Invalid embedding shape or dtype")
    if not np.isfinite(array).all() or np.iscomplexobj(array):
        raise ValueError("Embedding contains invalid values")
    array = array.astype(np.float64)
    norms = np.linalg.norm(array, axis=1)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
        raise ValueError("Embedding has an invalid norm")
    # Preserve float32 unit vectors exactly across cache read/write cycles.
    if np.all(np.abs(norms - 1.0) <= 1e-6):
        return array.astype(np.float32)
    return (array / norms[:, None]).astype(np.float32)
