"""Resource composition refuses mixed releases before any provider operation."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from rag_release.dense_resource import VerifiedDenseCollection
from rag_release.encoder_gateway import EncoderContract, PassageCanary, VerifiedQueryEncoder
from rag_release.manifest import ReleaseManifest, canonical_hash
from rag_release.model_plan import ReleaseModelPlan
from rag_release.prompts import prompt_fingerprints
from rag_release.sparse import VerifiedSparseArtifact
from services.release_runtime import ReleaseRuntime
from services import generation
from tests.integration.test_release_retriever import adapter as adapter
from tests.integration.test_verified_sparse_resource import resource_source as resource_source
from tests.unit.test_generation import FakeClientFactory, FakeStream, decode_event


@pytest.fixture
def runtime_case(adapter, resource_source):
    data = adapter.manifest.model_dump(exclude={"release_id"})
    data["prompts"].update(**prompt_fingerprints())
    manifest = ReleaseManifest.create(**data)
    sparse = VerifiedSparseArtifact(resource_source[0], manifest=manifest)
    dense = VerifiedDenseCollection(adapter.client, sparse=sparse)
    contract = EncoderContract.for_release(
        manifest, implementation_sha256="6"*64, dependency_lock_sha256="7"*64,
    )
    vectors = np.eye(2, manifest.embedding.dimensions, dtype=np.float32)
    canaries = tuple(PassageCanary(text=text, vector=tuple(vector.tolist()))
                     for text,vector in zip(["first reference","second reference"], vectors))
    class EncoderClient:
        def submit(self, *, api_name, **kwargs):
            def result(**_):
                if api_name == "/metadata":
                    return contract.model_dump(mode="json")
                vector = vectors[int(kwargs["text"] == "second reference")]
                return {"contract":contract.model_dump(mode="json"),
                        "input_sha256":canonical_hash(kwargs),"vector":vector.tolist()}
            return SimpleNamespace(result=result,cancel=lambda:None)
    encoder = VerifiedQueryEncoder(
        EncoderClient(), manifest=manifest, contract=contract, canaries=canaries,
    )
    retrieval = replace(adapter.value, manifest=manifest, sparse=sparse, qdrant=dense,
                        encode_query=encoder)
    models = ReleaseModelPlan.from_manifest(manifest, credentials={"GEMINI_API_KEY":"fixture-key"})
    return SimpleNamespace(value=ReleaseRuntime(retrieval=retrieval, models=models),
                           retrieval=retrieval, models=models, manifest=manifest)


def test_runtime_resources_and_reservation_belong_to_one_release(runtime_case):
    runtime = runtime_case.value
    assert runtime.release_id == runtime_case.manifest.release_id
    assert runtime.manifest == runtime.retrieval.manifest == runtime.models.manifest
    assert runtime.token_reservation(decompose=True) == runtime.models.token_reservation(decompose=True)
    with pytest.raises((AttributeError,TypeError)):
        runtime.models = None


def test_runtime_refuses_retrieval_and_models_from_different_releases(runtime_case):
    data = runtime_case.manifest.model_dump(exclude={"release_id"})
    data["providers"] = tuple({**provider, "model":"another-model"} for provider in data["providers"])
    manifest = ReleaseManifest.create(**data)
    models = ReleaseModelPlan.from_manifest(manifest,credentials={"GEMINI_API_KEY":"fixture-key"})
    with pytest.raises(ValueError):
        ReleaseRuntime(retrieval=runtime_case.retrieval,models=models)


def test_runtime_refuses_unverified_query_encoder_even_if_other_resources_match(runtime_case):
    retrieval = replace(runtime_case.retrieval,encode_query=lambda *_,**__:None)
    with pytest.raises(ValueError):
        ReleaseRuntime(retrieval=retrieval,models=runtime_case.models)


async def test_captured_runtime_survives_a_replacement_during_retrieval(runtime_case,monkeypatch):
    state=SimpleNamespace(runtime=runtime_case.value)
    captured=state.runtime
    async def run_sync(function,*args):
        result=function(*args)
        state.runtime=object()
        return result
    result=await captured.retrieve("question",["question"],run_sync=run_sync)
    assert result.sources and all(source.release_id==captured.release_id for source in result.sources)
    factory=FakeClientFactory([FakeStream(["answer"])])
    monkeypatch.setattr(generation,"AsyncOpenAI",factory)
    monkeypatch.setattr(generation,"get_settings",lambda:pytest.fail("Global settings read"))
    events=[decode_event(frame) async for frame in captured.stream_answer(
        "question",result.sources,message_id="message",
    )]
    assert events[-1][1]["model"]==runtime_case.manifest.providers[0].name
    assert all(source["release_id"]==captured.release_id for source in events[0][1]["sources"])
    assert all(source["score_kind"] in ("cohere","rrf") for source in events[0][1]["sources"])
    assert factory.clients[0].closed


async def test_closing_runtime_answer_closes_its_provider_stream(runtime_case,monkeypatch):
    async def run_sync(function,*args):
        return function(*args)
    sources=(await runtime_case.value.retrieve("question",["question"],run_sync=run_sync)).sources
    provider_stream=FakeStream(["partial","unused"])
    factory=FakeClientFactory([provider_stream])
    monkeypatch.setattr(generation,"AsyncOpenAI",factory)
    iterator=runtime_case.value.stream_answer("question",sources,message_id="message")
    assert decode_event(await anext(iterator))[0]=="sources"
    assert decode_event(await anext(iterator))[0]=="generation_start"
    assert decode_event(await anext(iterator))[0]=="token"
    await iterator.aclose()
    assert provider_stream.closed and factory.clients[0].closed


def test_runtime_decomposition_uses_its_captured_plan(runtime_case,monkeypatch):
    from services import decomposer
    requests=[]
    def create(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='["subquery"]'))])
    monkeypatch.setattr(decomposer,"get_settings",lambda:pytest.fail("Global settings read"))
    monkeypatch.setattr(decomposer,"OpenAI",lambda **_:SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),close=lambda:None,
    ))
    assert runtime_case.value.decompose_query("question")==["subquery"]
    assert requests[0]["model"]==runtime_case.manifest.decomposition.provider.model


@pytest.mark.parametrize("kind",["empty","other_release"])
async def test_no_generation_for_missing_or_mixed_release_sources(runtime_case,kind,monkeypatch):
    async def run_sync(function,*args):
        return function(*args)
    sources=(await runtime_case.value.retrieve("question",["question"],run_sync=run_sync)).sources
    if kind=="empty":
        sources=()
    else:
        sources=(sources[0].model_copy(update={"release_id":"0"*64}),)
    monkeypatch.setattr(generation,"AsyncOpenAI",lambda **_:pytest.fail("Provider must not open"))
    with pytest.raises(ValueError):
        async for _ in runtime_case.value.stream_answer("question",sources,message_id="message"):
            pass
