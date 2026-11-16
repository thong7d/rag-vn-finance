"""Immutable provider/prompt plans must drive calls without live global settings."""
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from rag_release.manifest import ReleaseManifest
from rag_release.model_plan import ReleaseModelPlan
from rag_release.prompts import prompt_fingerprints
from services import decomposer, generation
from tests.unit.test_generation import (
    FakeStream, collect_events, configure_generation as configure_generation,
)
from tests.unit.test_release_manifest import payload


@pytest.fixture
def model_case():
    data = payload()
    data["prompts"].update(**prompt_fingerprints(), temperature=0.3, max_output_tokens=123)
    data["providers"] = (
        {"name": "google-a", "provider": "google", "model": "release-google",
         "key_env": "GEMINI_API_KEY", "timeout_seconds": 4.0},
        {"name": "mistral-b", "provider": "mistral", "model": "mistral-small-2603",
         "key_env": "MISTRAL_API_KEY", "timeout_seconds": 6.0},
    )
    data["decomposition"].update(temperature=0.6, max_output_tokens=87)
    data["decomposition"]["provider"].update(model="release-decompose", timeout_seconds=3.0)
    manifest = ReleaseManifest.create(**data)
    credentials = {"GEMINI_API_KEY": "fixture-google", "MISTRAL_API_KEY": "fixture-mistral"}
    return SimpleNamespace(
        manifest=manifest, credentials=credentials,
        value=ReleaseModelPlan.from_manifest(manifest, credentials=credentials),
    )


def test_model_plan_captures_credentials_and_rejects_nested_mutation(model_case):
    case = model_case
    case.credentials["GEMINI_API_KEY"] = "later-secret"
    assert case.value.generation.providers[0].api_key.get_secret_value() == "fixture-google"
    assert case.value.decomposition.provider.api_key.get_secret_value() == "fixture-google"
    assert "fixture-google" not in repr(case.value)
    with pytest.raises(ValidationError):
        case.value.generation.providers[0].spec.model = "replacement"
    with pytest.raises(ValidationError):
        case.value.generation = None


@pytest.mark.parametrize("missing", ["GEMINI_API_KEY", "MISTRAL_API_KEY"])
def test_missing_declared_credentials_refuse_startup_instead_of_changing_fallback_order(
        model_case, missing):
    credentials = dict(model_case.credentials)
    credentials[missing] = ""
    with pytest.raises(ValueError):
        ReleaseModelPlan.from_manifest(model_case.manifest, credentials=credentials)


@pytest.mark.parametrize("field", ["generation_sha256", "decomposition_sha256"])
def test_actual_prompt_hashes_must_match_the_selected_manifest(model_case, field):
    data = model_case.manifest.model_dump(exclude={"release_id"})
    data["prompts"][field] = "0" * 64
    with pytest.raises(ValueError):
        ReleaseModelPlan.from_manifest(
            ReleaseManifest.create(**data), credentials=model_case.credentials,
        )


def test_token_reservation_covers_every_declared_attempt_and_decomposition(model_case):
    plan = model_case.value
    generation_cost = 2 * (24000 + 1024 + 123)
    assert plan.token_reservation(decompose=False) == generation_cost
    assert plan.token_reservation(decompose=True) == generation_cost + 24000 + 1024 + 87


def test_altered_plan_cannot_claim_an_unchanged_release(model_case):
    original = model_case.value
    data = original.model_dump()
    data["generation"]["prompts"]["max_output_tokens"] = 50
    with pytest.raises(ValueError):
        ReleaseModelPlan.model_validate(data)


async def test_generation_uses_captured_order_models_timeouts_and_prompt_limits(
        model_case, configure_generation, monkeypatch):
    factory = configure_generation([
        FakeStream(["partial", RuntimeError("fixture")]), FakeStream(["final"]),
    ])
    options, requests = [], []
    def client(**kwargs):
        options.append(kwargs)
        value = factory(**kwargs)
        original_create = value.create
        async def create(**request):
            requests.append(request)
            return await original_create(**request)
        value.create = create
        return value
    monkeypatch.setattr(generation, "AsyncOpenAI", client)
    monkeypatch.setattr(generation, "get_settings", lambda: pytest.fail("Global settings read"))
    events = await collect_events(
        question="question", sources=[{"text": "evidence" * 30000}], message_id="m",
        plan=model_case.value.generation,
    )
    assert [p["model"] for kind,p in events if kind == "generation_start"] == ["google-a","mistral-b"]
    assert events[-1][1]["full_answer"] == "final"
    assert [r["model"] for r in requests] == ["release-google","mistral-small-2603"]
    assert all(r["temperature"] == 0.3 and r["max_tokens"] == 123 for r in requests)
    assert [o["timeout"].read for o in options] == [4.0,6.0]
    assert all(o["max_retries"] == 0 for o in options)
    assert all(sum(len(m["content"].encode("utf-8")) for m in r["messages"]) <= 24000 for r in requests)
    assert all(c.closed for c in factory.clients)


def test_decomposition_uses_captured_provider_and_its_own_limits(model_case, monkeypatch):
    calls = {}
    def create(**kwargs):
        calls["request"] = kwargs
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content='["first", "second", "third", "fourth"]'),
        )])
    def factory(**kwargs):
        calls["options"] = kwargs
        return SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
            close=lambda: calls.update(closed=True),
        )
    monkeypatch.setattr(decomposer, "OpenAI", factory)
    monkeypatch.setattr(decomposer, "get_settings", lambda: pytest.fail("Global settings read"))
    result = decomposer.decompose_query("question", plan=model_case.value.decomposition)
    assert result == ["first","second","third"]
    assert calls["request"]["model"] == "release-decompose"
    assert calls["request"]["temperature"] == 0.6 and calls["request"]["max_tokens"] == 87
    assert calls["options"]["timeout"] == 3.0 and calls["options"]["max_retries"] == 0
    assert calls["closed"] is True


@pytest.mark.parametrize("question", ["", " ", "x" * 4001, None])
async def test_invalid_generation_input_does_not_open_provider(
        model_case, configure_generation, question):
    factory = configure_generation([])
    with pytest.raises(ValueError):
        await collect_events(question=question, sources=[], plan=model_case.value.generation)
    assert not factory.clients


def test_decomposition_rejects_oversized_prompt_before_provider_use(model_case, monkeypatch):
    monkeypatch.setattr(decomposer, "OpenAI", lambda **_: pytest.fail("Provider must not open"))
    monkeypatch.setattr(decomposer, "get_settings", lambda: pytest.fail("Global settings read"))
    question = "x" * 4001
    with pytest.raises(ValueError):
        decomposer.decompose_query(question, plan=model_case.value.decomposition)


async def test_provider_cancellation_with_release_plan_does_not_start_fallback(
        model_case, configure_generation):
    import asyncio
    factory = configure_generation([FakeStream([asyncio.CancelledError()])])
    with pytest.raises(asyncio.CancelledError):
        await collect_events(question="question", sources=[], plan=model_case.value.generation)
    assert len(factory.clients) == 1 and factory.clients[0].closed
