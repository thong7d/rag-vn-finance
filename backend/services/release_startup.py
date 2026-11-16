"""Tracked startup of one immutable release; SDK resources outlive cancelled workers."""
import asyncio
import json
import hashlib
import threading
import time
from contextlib import ExitStack, suppress
from pathlib import Path

import httpx
import numpy as np
from pydantic import Field, SecretStr, model_validator
from qdrant_client import QdrantClient

from rag_release.chunking import Chunk
from rag_release.dense_resource import VerifiedDenseCollection
from rag_release.encoder_gateway import EncoderContract, PassageCanary, VerifiedQueryEncoder
from rag_release.manifest import BuildSpec, Commit, FrozenModel, Sha256, canonical_bytes, canonical_hash
from rag_release.model_plan import ReleaseModelPlan
from rag_release.serving_retrieval import ReleaseRetriever
from rag_release.sparse import VerifiedSparseArtifact
from services.encoder_http import EncoderHTTPClient, space_url
from services.release_clients import CohereReranker
from services.release_download import fetch_sqlite, hub_response
from services.release_runtime import ReleaseRuntime


class EncoderDeployment(FrozenModel):
    space_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
    revision: Commit
    contract: EncoderContract


class ReferenceArtifact(FrozenModel):
    path: Path
    sha256: Sha256


class RuntimeStartupConfig(FrozenModel):
    models: ReleaseModelPlan
    deployed_build: BuildSpec
    encoder: EncoderDeployment
    reference: ReferenceArtifact
    hf_token: SecretStr = Field(repr=False)
    qdrant_url: str = Field(repr=False)
    qdrant_api_key: SecretStr = Field(repr=False)
    cohere_api_key: SecretStr = Field(repr=False)

    @model_validator(mode="after")
    def consistent_deployment(self):
        manifest = self.models.manifest
        expected = EncoderContract.for_release(
            manifest, implementation_sha256=self.encoder.contract.implementation_sha256,
            dependency_lock_sha256=self.encoder.contract.dependency_lock_sha256,
        )
        if self.deployed_build != manifest.build or self.encoder.contract != expected:
            raise ValueError("Deployed build or encoder contract differs from the release")
        url = httpx.URL(self.qdrant_url)
        local = url.host in {"127.0.0.1", "localhost", "::1"}
        if (not url.is_absolute_url or not url.host
                or url.username or url.password or url.query or url.fragment
                or (url.scheme != "https" and not (local and url.scheme == "http"))):
            raise ValueError("Qdrant endpoint must use trusted deployment transport")
        if (not self.cohere_api_key.get_secret_value().strip()
                or (not local and not self.qdrant_api_key.get_secret_value().strip())):
            raise ValueError("A declared retrieval credential is missing")
        return self


class _Reference(PassageCanary):
    chunk_id: Sha256
    doc_id: str = Field(min_length=1, max_length=160)


class _References(FrozenModel):
    release_id: Sha256
    vectors_sha256: Sha256
    references: tuple[_Reference, ...] = Field(min_length=2, max_length=4)


def _references(config):
    path = config.reference.path
    if path.is_symlink() or not path.is_file():
        raise ValueError("Encoder reference artifact must be a regular deployment-owned file")
    with path.open("rb") as stream:
        raw = stream.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024 or hashlib.sha256(raw).hexdigest() != config.reference.sha256:
        raise ValueError("Encoder reference artifact checksum or size differs")
    bundle = _References.model_validate_json(raw)
    manifest = config.models.manifest
    refs = bundle.references
    if (bundle.release_id != manifest.release_id or bundle.vectors_sha256 != manifest.qdrant.vectors_sha256
            or len({ref.chunk_id for ref in refs}) != len(refs)
            or len({ref.text for ref in refs}) != len(refs)
            or len({ref.vector for ref in refs}) != len(refs)):
        raise ValueError("Encoder reference artifact belongs to another release")
    for ref in refs:
        vector = np.asarray(ref.vector, dtype=np.float64)
        if (vector.shape != (manifest.embedding.dimensions,) or not np.isfinite(vector).all()
                or np.max(np.abs(vector)) > 1.00001
                or abs(float(np.linalg.norm(vector)) - 1.0) > 1e-5):
            raise ValueError("Encoder reference vector is invalid")
    return refs


class _OwnedRuntime:
    def __init__(self, runtime, stack):
        self.runtime, self.stack = runtime, stack
        self.lock, self.closed = threading.Lock(), False

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.stack.close()


def _observe_exception(task):
    if not task.cancelled():
        task.exception()


class RuntimeInitializer:
    """The application owns this object and awaits aclose after request workers drain.

    Cancellation/timeout stops async I/O immediately and signals synchronous checkpoints.
    A retained cleanup task drains any in-flight SDK call and closes even a late result;
    neither the builder thread nor its callbacks may publish application readiness.
    """
    def __init__(self, config: RuntimeStartupConfig, *, cache: Path, max_seconds: float = 120,
                 transport_factory=None, qdrant_factory=QdrantClient, encoder_factory=EncoderHTTPClient):
        if type(max_seconds) not in (int, float) or not np.isfinite(max_seconds) or not 0 < max_seconds <= 300:
            raise ValueError("Startup deadline must be within 300 seconds")
        self.config, self.cache = RuntimeStartupConfig.model_validate(config), Path(cache)
        self.refs = _references(self.config)
        self.max_seconds = float(max_seconds)
        self.transport_factory = transport_factory or (lambda: httpx.AsyncHTTPTransport(retries=0))
        self.qdrant_factory, self.encoder_factory = qdrant_factory, encoder_factory
        self.cancelled = threading.Event()
        self._task = self._worker = self._closing = None
        self._deadline = None

    def _check(self):
        if self.cancelled.is_set():
            raise InterruptedError("Release startup cancelled")
        if self._deadline is not None and time.monotonic() >= self._deadline:
            raise TimeoutError("Release startup deadline exceeded")

    async def _probe(self):
        profile = self.config.encoder
        async with self.transport_factory() as transport:
            async with hub_response(
                transport, f"https://huggingface.co/api/spaces/{profile.space_id}",
                self.config.hf_token.get_secret_value(),
            ) as response:
                raw = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=65536):
                    raw.extend(chunk)
                    if len(raw) > 262144:
                        raise ValueError("Encoder deployment metadata is oversized")
        try:
            data = json.loads(raw)
        except (ValueError, UnicodeError):
            raise ValueError("Encoder deployment metadata is invalid") from None
        runtime = data.get("runtime") if isinstance(data, dict) else None
        if (not isinstance(runtime, dict) or data.get("id") != profile.space_id
                or data.get("sha") != profile.revision
                or runtime.get("sha") != profile.revision or runtime.get("stage") != "RUNNING"):
            raise ValueError("The exact encoder source is not running")
        return space_url(data.get("host", ""))

    def _construct(self, path, origin, loop):
        self._check()
        config, manifest = self.config, self.config.models.manifest
        sparse = VerifiedSparseArtifact(path, manifest=manifest)
        self._check()
        payloads = sparse.hydrate([ref.chunk_id for ref in self.refs])
        for ref in self.refs:
            if ref.chunk_id not in payloads:
                raise ValueError("Encoder reference chunk is not in the release")
            chunk = Chunk.model_validate_json(canonical_bytes(payloads[ref.chunk_id]))
            if (chunk.doc_id != ref.doc_id or chunk.text != ref.text
                    or canonical_hash(chunk.model_dump(mode="json", exclude={"chunk_id"})) != ref.chunk_id):
                raise ValueError("Encoder reference text or identity differs from SQLite")
        with ExitStack() as stack:
            self._check()
            qdrant = self.qdrant_factory(
                url=config.qdrant_url, api_key=config.qdrant_api_key.get_secret_value() or None,
                timeout=10, check_compatibility=False,
            )
            stack.callback(qdrant.close)
            self._check()
            dense = VerifiedDenseCollection(
                qdrant, sparse=sparse, cancelled=self.cancelled,
                max_seconds=min(300, self._deadline - time.monotonic()),
            )
            self._check()
            client = self.encoder_factory(origin, loop=loop, token=config.hf_token.get_secret_value() or None)
            stack.callback(client.close)
            encoder = VerifiedQueryEncoder(
                client, manifest=manifest, contract=config.encoder.contract,
                canaries=tuple(PassageCanary(text=ref.text, vector=ref.vector) for ref in self.refs),
                timeout_seconds=15.0, startup_check=self._check,
            )
            runtime = ReleaseRuntime(
                retrieval=ReleaseRetriever(
                    manifest=manifest, sparse=sparse, qdrant=dense, encode_query=encoder,
                    rerank=CohereReranker(config.cohere_api_key),
                ), models=config.models,
            )
            self._check()
            return _OwnedRuntime(runtime, stack.pop_all())

    async def _initialize(self):
        self._check()
        origin = await self._probe()
        self._check()
        path = await fetch_sqlite(
            self.config.models.manifest.sqlite, cache=self.cache,
            token=self.config.hf_token.get_secret_value() or None,
            transport=self.transport_factory(),
        )
        self._check()
        self._worker = asyncio.create_task(asyncio.to_thread(self._construct, path, origin, asyncio.get_running_loop()))
        self._worker.add_done_callback(_observe_exception)
        owned = await asyncio.shield(self._worker)
        self._check()
        if await self._probe() != origin:
            raise ValueError("Encoder deployment origin changed during startup")
        self._check()
        return owned.runtime

    async def _drain(self):
        if self._task is not None:
            with suppress(asyncio.CancelledError, Exception):
                await self._task
        if self._worker is not None:
            try:
                owned = await asyncio.shield(self._worker)
            except Exception:
                return  # The builder's ExitStack already closed partial resources.
            await asyncio.to_thread(owned.close)

    def _begin_close(self):
        if self._closing is None:
            self.cancelled.set()
            if self._task is not None and not self._task.done() and not self._task.cancelling():
                self._task.cancel()
            self._closing = asyncio.create_task(self._drain())
            self._closing.add_done_callback(_observe_exception)

    async def wait(self) -> ReleaseRuntime:
        if self.cancelled.is_set():
            raise RuntimeError("Release initializer is closed")
        if self._task is not None and self._task.done():
            try:
                return self._task.result()
            except BaseException:
                self._begin_close()
                raise
        if self._task is None:
            self._deadline = time.monotonic() + self.max_seconds
            self._task = asyncio.create_task(self._initialize())
            self._task.add_done_callback(_observe_exception)
        try:
            async with asyncio.timeout(max(0, self._deadline - time.monotonic())):
                runtime = await asyncio.shield(self._task)
            self._check()
            return runtime
        except BaseException:
            self._begin_close()
            raise

    async def aclose(self):
        self._begin_close()
        await asyncio.shield(self._closing)
