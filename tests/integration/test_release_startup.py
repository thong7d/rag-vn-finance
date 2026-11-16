"""Startup owns downloads/workers/clients and never exposes a cancelled late result."""
import asyncio
import threading
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from pydantic import SecretStr

from rag_release.encoder_gateway import EncoderContract
from rag_release.manifest import ReleaseManifest,canonical_bytes,canonical_hash,file_sha256
from rag_release.model_plan import ReleaseModelPlan
from rag_release.prompts import prompt_fingerprints
from rag_release.sparse import VerifiedSparseArtifact
from services.release_startup import (
    EncoderDeployment,ReferenceArtifact,RuntimeInitializer,RuntimeStartupConfig,
)
from tests.integration.test_release_retriever import adapter as adapter
from tests.integration.test_verified_sparse_resource import resource_source as resource_source


@pytest.fixture
def startup_case(adapter,resource_source,tmp_path):
    data=adapter.manifest.model_dump(exclude={"release_id"})
    data["prompts"].update(**prompt_fingerprints())
    manifest=ReleaseManifest.create(**data)
    sparse=VerifiedSparseArtifact(resource_source[0],manifest=manifest)
    rows=sparse.hydrate(adapter.ids)
    vectors=np.eye(2,manifest.embedding.dimensions,dtype=np.float32)
    refs=[{"chunk_id":cid,"doc_id":rows[cid]["doc_id"],"text":rows[cid]["text"],
           "vector":vector.tolist()} for cid,vector in zip(adapter.ids,vectors)]
    path=tmp_path/"references.json"
    path.write_bytes(canonical_bytes({"release_id":manifest.release_id,
                                     "vectors_sha256":manifest.qdrant.vectors_sha256,"references":refs}))
    contract=EncoderContract.for_release(
        manifest,implementation_sha256="6"*64,dependency_lock_sha256="7"*64,
    )
    models=ReleaseModelPlan.from_manifest(manifest,credentials={"GEMINI_API_KEY":"fixture-provider"})
    config=RuntimeStartupConfig(
        models=models,deployed_build=manifest.build,
        encoder=EncoderDeployment(space_id="fixture/encoder",revision="9"*40,contract=contract),
        reference=ReferenceArtifact(path=path,sha256=file_sha256(path)),
        hf_token=SecretStr("fixture-hub"),qdrant_url="https://fixture.qdrant.invalid",
        qdrant_api_key=SecretStr("fixture-qdrant"),cohere_api_key=SecretStr("fixture-cohere"),
    )
    state=SimpleNamespace(qdrant=[],gradio=[],http_calls=[],space_calls=0,failure=None,
                          entered=threading.Event(),release=threading.Event(),block=False)
    class Dense(type(adapter.client)):
        def close(self):
            self.closed=True
        def get_collection(self,*args,**kwargs):
            if state.failure=="collection":
                raise RuntimeError("fixture collection failure")
            return super().get_collection(*args,**kwargs)
    def qdrant_factory(**kwargs):
        assert kwargs["timeout"]==10 and kwargs["check_compatibility"] is False
        value=Dense(sparse)
        value.closed=False
        state.qdrant.append(value)
        return value
    class Gradio:
        closed=False
        calls=[]
        def submit(self,*,api_name,**kwargs):
            self.calls.append(api_name)
            def result(*,timeout):
                assert timeout<=15
                if api_name=="/metadata":
                    raw=contract.model_dump(mode="json")
                    if state.failure=="metadata":
                        raw["revision"]="0"*40
                    if state.block:
                        state.entered.set()
                        assert state.release.wait(5),"fixture release not signalled"
                    return raw
                if state.failure=="canary":
                    raise RuntimeError("fixture canary failure")
                values=next(item["vector"] for item in refs if item["text"]==kwargs["text"])
                return {"contract":contract.model_dump(mode="json"),
                        "input_sha256":canonical_hash(kwargs),"vector":values}
            return SimpleNamespace(result=result,cancel=lambda:None)
        def close(self):
            self.closed=True
    def encoder_factory(origin,**kwargs):
        assert origin=="https://fixture-encoder.hf.space" and kwargs["token"]=="fixture-hub"
        value=Gradio()
        value.calls=[]
        state.gradio.append(value)
        return value
    async def respond(request):
        state.http_calls.append(request)
        if request.url.path.startswith("/api/spaces/"):
            state.space_calls+=1
            revision="0"*40 if state.failure=="space" or (
                state.failure=="changed_space" and state.space_calls>1) else "9"*40
            return httpx.Response(200,json={"id":"fixture/encoder","host":"https://fixture-encoder.hf.space",
                                            "sha":revision,"runtime":{"sha":revision,"stage":"RUNNING"}})
        assert "/resolve/"+"1"*40+"/" in str(request.url)
        return httpx.Response(200,content=resource_source[0].read_bytes())
    def create(**kwargs):
        return RuntimeInitializer(
            config,cache=tmp_path/"cache",
            transport_factory=lambda:httpx.MockTransport(respond),
            qdrant_factory=qdrant_factory,encoder_factory=encoder_factory,**kwargs,
        )
    return SimpleNamespace(config=config,state=state,create=create,path=path,manifest=manifest)


async def test_completed_runtime_is_not_expired_by_the_old_startup_deadline(startup_case,monkeypatch):
    from services import release_startup
    case=startup_case
    owner=case.create()
    runtime=await owner.wait()
    try:
        monkeypatch.setattr(release_startup,"time",SimpleNamespace(monotonic=lambda:10**20))
        assert await owner.wait() is runtime
        assert not case.state.qdrant[0].closed and not case.state.gradio[0].closed
    finally:
        await owner.aclose()


async def test_corrupt_cached_bytes_are_reverified_before_creating_clients(startup_case):
    case=startup_case
    owner=case.create()
    folder=owner.cache/case.manifest.sqlite.sha256
    folder.mkdir(parents=True)
    (folder/"index.sqlite").write_bytes(b"!"*case.manifest.sqlite.size_bytes)
    with pytest.raises(ValueError):
        await owner.wait()
    await owner.aclose()
    assert not case.state.qdrant and not case.state.gradio


async def test_cancel_during_download_cleans_stream_and_never_starts_worker(startup_case):
    case=startup_case
    entered=asyncio.Event()
    closed=asyncio.Event()
    class Blocked(httpx.AsyncByteStream):
        async def __aiter__(self):
            entered.set()
            yield b"prefix"
            await asyncio.Event().wait()
        async def aclose(self):
            closed.set()
    async def respond(request):
        if request.url.path.startswith("/api/spaces/"):
            return httpx.Response(200,json={"id":"fixture/encoder","host":"https://fixture-encoder.hf.space",
                                            "sha":"9"*40,"runtime":{"sha":"9"*40,"stage":"RUNNING"}})
        return httpx.Response(200,stream=Blocked())
    owner=case.create()
    owner.transport_factory=lambda:httpx.MockTransport(respond)
    task=asyncio.create_task(owner.wait())
    await asyncio.wait_for(entered.wait(),20)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.wait_for(owner.aclose(),20)
    assert closed.is_set() and not case.state.qdrant and not case.state.gradio
    assert not list(owner.cache.iterdir())


async def test_functional_startup_timeout_drains_blocked_worker_without_more_canaries(
        startup_case,monkeypatch):
    from services import release_startup
    controls=[]
    class AsyncioProxy:
        def __getattr__(self,name):
            return getattr(asyncio,name)
        def timeout(self,seconds):
            assert 0<seconds<=120
            context=asyncio.timeout(None)
            controls.append(context)
            return context
    monkeypatch.setattr(release_startup,"asyncio",AsyncioProxy())
    case=startup_case
    case.state.block=True
    owner=case.create()
    task=asyncio.create_task(owner.wait())
    try:
        assert await asyncio.to_thread(case.state.entered.wait,20)
        controls[0].reschedule(asyncio.get_running_loop().time())
        with pytest.raises(TimeoutError):
            await task
        assert not case.state.gradio[0].closed
    finally:
        case.state.release.set()
        await asyncio.wait_for(owner.aclose(),20)
    assert case.state.gradio[0].calls==["/metadata"]
    assert all(client.closed for client in case.state.qdrant+case.state.gradio)



async def test_complete_startup_returns_one_verified_runtime_and_closes_idempotently(startup_case):
    case=startup_case
    owner=case.create()
    runtime=await owner.wait()
    assert runtime.manifest==case.manifest and case.state.space_calls==2
    assert runtime.retrieval.encode_query.manifest==case.manifest
    assert case.state.gradio[0].calls==["/metadata","/encode_pinned","/encode_pinned"]
    assert not case.state.qdrant[0].closed and not case.state.gradio[0].closed
    assert await owner.wait() is runtime
    await owner.aclose()
    await owner.aclose()
    assert case.state.qdrant[0].closed and case.state.gradio[0].closed


@pytest.mark.parametrize("failure",["space","collection","metadata","canary","changed_space"])
async def test_failed_startup_closes_every_created_client(startup_case,failure):
    case=startup_case
    case.state.failure=failure
    owner=case.create()
    with pytest.raises((ValueError,RuntimeError)):
        await owner.wait()
    await owner.aclose()
    assert all(client.closed for client in case.state.qdrant+case.state.gradio)
    with pytest.raises(RuntimeError):
        await owner.wait()


async def test_reference_checksum_failure_precedes_network_and_client_creation(startup_case):
    case=startup_case
    case.path.write_bytes(case.path.read_bytes()+b" ")
    with pytest.raises(ValueError):
        owner=case.create()
        await owner.wait()
    assert not case.state.http_calls and not case.state.qdrant and not case.state.gradio


async def test_deployed_build_mismatch_refuses_without_network(startup_case):
    case=startup_case
    data=case.config.model_dump()
    data["deployed_build"]["git_commit"]="0"*40
    with pytest.raises(ValueError):
        RuntimeStartupConfig.model_validate(data)
    assert not case.state.http_calls


async def test_cancel_during_encoder_metadata_stops_before_any_canary_and_drains(startup_case):
    case=startup_case
    case.state.block=True
    owner=case.create()
    task=asyncio.create_task(owner.wait())
    assert await asyncio.to_thread(case.state.entered.wait,20)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    closing=asyncio.create_task(owner.aclose())
    await asyncio.sleep(0)
    assert not closing.done()
    case.state.release.set()
    await asyncio.wait_for(closing,20)
    assert case.state.gradio[0].calls==["/metadata"]
    assert all(client.closed for client in case.state.qdrant+case.state.gradio)
    with pytest.raises(RuntimeError):
        await owner.wait()


async def test_late_worker_success_after_cancel_is_closed_and_never_exposed(startup_case,monkeypatch):
    case=startup_case
    owner=case.create()
    original=owner._construct
    built=threading.Event()
    release=threading.Event()
    def late(*args,**kwargs):
        result=original(*args,**kwargs)
        built.set()
        assert release.wait(5)
        return result
    monkeypatch.setattr(owner,"_construct",late)
    task=asyncio.create_task(owner.wait())
    assert await asyncio.to_thread(built.wait,20)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    await asyncio.wait_for(owner.aclose(),20)
    assert all(client.closed for client in case.state.qdrant+case.state.gradio)
