"""Fail-closed release encoder handshake, passage canaries and response validation.

The caller owns the supplied Gradio client and closes it on startup failure/shutdown.
Remote metadata plus numerical canaries are operational checks, not hardware attestation.
"""
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from pydantic import Field, field_validator

from rag_release.manifest import (
    Commit, EmbeddingSpec, FrozenModel, Name, ReleaseManifest, Sha256,
    canonical_bytes, canonical_hash,
)


class EncoderContract(FrozenModel):
    schema_version: Literal[1]
    model: Name
    revision: Commit
    tokenizer: Name
    tokenizer_revision: Commit
    pooling: Literal["masked_mean"]
    normalized: Literal[True]
    dtype: Literal["float32"]
    dimensions: int = Field(ge=1, le=8192)
    max_length: int = Field(ge=32, le=8192)
    query_prefix: str = Field(min_length=1, max_length=64)
    passage_prefix: str = Field(min_length=1, max_length=64)
    implementation_sha256: Sha256
    dependency_lock_sha256: Sha256

    @field_validator("schema_version", mode="before")
    @classmethod
    def integer_version(cls, value):
        if type(value) is not int:
            raise ValueError("Encoder schema version must be an integer")
        return value

    @field_validator("normalized", mode="before")
    @classmethod
    def boolean_normalized(cls, value):
        if type(value) is not bool:
            raise ValueError("Encoder normalization must be a boolean")
        return value

    @classmethod
    def for_release(cls, manifest: ReleaseManifest, *, implementation_sha256: str,
                    dependency_lock_sha256: str):
        embedding, chunker = manifest.embedding, manifest.chunker
        return cls(
            schema_version=1, model=embedding.model, revision=embedding.revision,
            tokenizer=chunker.tokenizer, tokenizer_revision=chunker.tokenizer_revision,
            pooling="masked_mean", normalized=embedding.normalized, dtype=embedding.dtype,
            dimensions=embedding.dimensions, max_length=embedding.max_length,
            query_prefix=embedding.query_prefix, passage_prefix=embedding.passage_prefix,
            implementation_sha256=implementation_sha256,
            dependency_lock_sha256=dependency_lock_sha256,
        )


class PassageCanary(FrozenModel):
    text: str = Field(min_length=1, max_length=16000)
    vector: tuple[float, ...] = Field(min_length=1, max_length=8192)


class EncodingResponse(FrozenModel):
    contract: EncoderContract
    input_sha256: Sha256
    vector: tuple[float, ...] = Field(min_length=1, max_length=8192)


def _parse(model, raw):
    try:
        data = raw.encode("utf-8") if isinstance(raw, str) else canonical_bytes(raw)
        if len(data) > 200_000:
            raise ValueError("Oversized encoder response")
        return model.model_validate_json(data)
    except (ValueError, TypeError, OverflowError):
        # Third-party exceptions must not echo vector/input/credential material.
        raise ValueError("Invalid encoder response contract") from None


def _unit_vector(values, dimensions):
    vector = np.asarray(values, dtype=np.float32)
    if (vector.shape != (dimensions,) or not np.isfinite(vector).all()
            or abs(float(np.linalg.norm(vector.astype(np.float64))) - 1.0) > 1e-5):
        raise ValueError("Invalid encoder vector dimensions, values or normalization")
    return vector


def _invoke(client, endpoint, timeout_seconds, **kwargs):
    # The owned client protocol supplies submit/result and best-effort cancellation.
    # Production HTTP lifecycle/deadline ownership lives in services.encoder_http.
    job = client.submit(api_name=endpoint, **kwargs)
    try:
        return job.result(timeout=timeout_seconds)
    except BaseException:
        try:
            job.cancel()
        except Exception:
            pass
        raise


def _encode(client, contract, text, kind, timeout_seconds):
    raw = _invoke(client, "/encode_pinned", timeout_seconds, text=text, kind=kind)
    response = _parse(EncodingResponse, raw)
    if (response.contract != contract
            or response.input_sha256 != canonical_hash({"kind": kind, "text": text})):
        raise ValueError("Encoder response identity or input binding differs")
    return _unit_vector(response.vector, contract.dimensions)


@dataclass(frozen=True, init=False)
class VerifiedQueryEncoder:
    """Published only after an exact handshake and two to four reference canaries."""
    manifest: ReleaseManifest
    contract: EncoderContract
    timeout_seconds: float
    _client: object = field(repr=False, compare=False)

    def __init__(self, client, *, manifest: ReleaseManifest, contract: EncoderContract,
                 canaries: tuple[PassageCanary, ...], timeout_seconds: float = 15.0,
                 startup_check: Callable[[], None] | None = None):
        if (type(timeout_seconds) not in (float, int) or not math.isfinite(timeout_seconds)
                or not 0 < timeout_seconds <= 15):
            raise ValueError("Encoder job timeout must be positive and at most 15 seconds")
        if startup_check is not None and not callable(startup_check):
            raise ValueError("Invalid encoder startup checkpoint")
        check = startup_check if startup_check is not None else lambda: None
        expected = EncoderContract.for_release(
            manifest, implementation_sha256=contract.implementation_sha256,
            dependency_lock_sha256=contract.dependency_lock_sha256,
        )
        if contract != expected:
            raise ValueError("Encoder contract differs from the selected release")
        if (type(canaries) is not tuple or not 2 <= len(canaries) <= 4
                or len({canary.text for canary in canaries}) != len(canaries)):
            raise ValueError("Encoder startup needs two to four distinct passage canaries")
        references = []
        for canary in canaries:
            if not canary.text.strip():
                raise ValueError("Encoder canary text must be nonempty")
            references.append(_unit_vector(canary.vector, contract.dimensions))
        if len({reference.tobytes() for reference in references}) != len(references):
            raise ValueError("Encoder canary vectors must be distinct")
        check()
        observed = _parse(EncoderContract, _invoke(client, "/metadata", timeout_seconds))
        check()
        if observed != contract:
            raise ValueError("Encoder metadata differs from the selected release")
        for canary, reference in zip(canaries, references, strict=True):
            check()
            actual = _encode(client, contract, canary.text, "passage", timeout_seconds)
            check()
            # Fixed FP32 tolerances; callers cannot weaken acceptance thresholds.
            actual64, reference64 = actual.astype(np.float64), reference.astype(np.float64)
            cosine = float(np.dot(actual64, reference64) / (
                np.linalg.norm(actual64) * np.linalg.norm(reference64)
            ))
            if float(np.max(np.abs(actual - reference))) > 5e-5 or cosine < 1.0 - 1e-5:
                raise ValueError("Encoder passage canary differs from the pinned GPU artifact")
        check()
        object.__setattr__(self, "manifest", manifest)
        object.__setattr__(self, "contract", contract)
        object.__setattr__(self, "timeout_seconds", float(timeout_seconds))
        object.__setattr__(self, "_client", client)

    def __call__(self, query: str, *, spec: EmbeddingSpec) -> np.ndarray:
        if spec != self.manifest.embedding:
            raise ValueError("Query encoder belongs to another release specification")
        if not isinstance(query, str) or not query.strip() or len(query) > 4000:
            raise ValueError("Encoder needs bounded nonempty question text")
        vector = _encode(self._client, self.contract, query, "query", self.timeout_seconds)
        # Bytes-backed results cannot be made writable by another retrieval thread.
        return np.frombuffer(vector.tobytes(), dtype=np.float32)
