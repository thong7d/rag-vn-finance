"""External SDK boundaries have bounded waits, explicit retries and owned resources."""
from types import SimpleNamespace

import numpy as np
import pytest

from services import decomposer, embedding


def test_decomposer_has_no_hidden_retry_closes_client_and_redacts_content(monkeypatch, caplog):
    calls = {}
    client = SimpleNamespace()
    client.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **_: SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='["private sub-query"]'))],
    )))
    client.close = lambda: calls.update(closed=True)

    def factory(**kwargs):
        calls.update(kwargs)
        return client

    monkeypatch.setattr(decomposer, "OpenAI", factory)
    monkeypatch.setattr(decomposer, "get_settings", lambda: SimpleNamespace(
        decompose_max_subqueries=3, gemini_api_key_2=None, gemini_api_key="fake-key",
        provider_timeout_seconds=8, max_input_bytes=24000,
    ))
    assert decomposer.decompose_query("private question") == ["private sub-query"]
    assert calls.get("closed") is True and calls.get("max_retries") == 0
    assert calls.get("timeout") <= 15
    assert "private sub-query" not in caplog.text


@pytest.mark.parametrize("timeout", [False, True])
def test_embedding_job_has_bounded_wait_and_cancels_once_on_timeout(monkeypatch, timeout):
    calls = {"submitted": 0, "cancelled": 0}

    def result(*, timeout):
        calls["timeout"] = timeout
        if fail:
            raise TimeoutError("fixture timeout")
        return [0.1] * 1024

    fail = timeout
    job = SimpleNamespace(result=result, cancel=lambda: calls.update(cancelled=calls["cancelled"] + 1))

    def submit(**kwargs):
        calls["submitted"] += 1
        assert kwargs["text"].startswith("query: ")
        return job

    monkeypatch.setattr(embedding, "get_settings", lambda: SimpleNamespace(
        hf_embedding_space="fixture/space", hf_token="", embedding_timeout_seconds=15,
    ))
    fake_client = SimpleNamespace(submit=submit)
    monkeypatch.setattr(embedding, "Client", lambda *_args, **_kwargs: fake_client)
    model = embedding.OpenRouterEmbeddingAPI()
    model._client = fake_client
    if timeout:
        with pytest.raises(TimeoutError):
            model.encode("a question")
        assert calls["cancelled"] == 1
    else:
        vector = model.encode("a question")
        assert vector.shape == (1, 1024) and np.isfinite(vector).all()
    assert calls["submitted"] == 1 and calls["timeout"] <= 20
