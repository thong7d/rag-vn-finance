"""Provider calls fit the reserved envelope without hidden SDK retries."""
import pytest

from services import generation
from tests.unit.test_generation import configure_generation as configure_generation, FakeStream, collect_events


def test_prompt_truncates_context_at_a_utf8_boundary_without_losing_the_question():
    question = "What changed in the historical corpus?"
    prompt = generation._build_user_prompt(question, ["Evidence " + "界" * 100000], max_bytes=2000)
    assert len(prompt.encode("utf-8")) <= 2000
    assert question in prompt and "Evidence" in prompt
    assert "\ufffd" not in prompt


def test_prompt_rejects_an_envelope_too_small_for_the_question():
    with pytest.raises(ValueError):
        generation._build_user_prompt("question " * 100, ["context"], max_bytes=10)


@pytest.mark.asyncio
async def test_provider_has_explicit_timeouts_and_no_hidden_retries(configure_generation, monkeypatch):
    configure_generation([FakeStream(["answer"])])
    original = generation.AsyncOpenAI
    options = []

    def recording_factory(**kwargs):
        options.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(generation, "AsyncOpenAI", recording_factory)
    await collect_events(question="A financial question?", sources=[])
    assert options and options[0].get("max_retries") == 0
    timeout = options[0].get("timeout")
    assert timeout is not None
    assert timeout.read <= 15 and timeout.connect <= 5
