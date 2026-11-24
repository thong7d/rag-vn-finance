"""Startup must preserve main's OOM fix and the platform's readiness refusal."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import main


@pytest.mark.parametrize("count,status,valid", [(64197, "green", True), (0, "green", False),
                                               (100, "red", False)])
async def test_collection_probe_does_not_preload_corpus(monkeypatch, count, status, valid):
    monkeypatch.setattr(main, "get_settings", lambda: SimpleNamespace(
        environment="test", qdrant_url="https://fixture.invalid", qdrant_api_key="",
        chunk_strategy="fixture",
    ))
    monkeypatch.setattr(main, "init_db", lambda: False)
    monkeypatch.setattr(main, "get_sqlite_path", lambda: "fixture.sqlite")
    client = SimpleNamespace(
        get_collection=AsyncMock(return_value=SimpleNamespace(points_count=count, status=status)),
        close=AsyncMock(), scroll=AsyncMock(side_effect=AssertionError("Full corpus preload")),
    )
    monkeypatch.setattr(main, "AsyncQdrantClient", lambda **_: client)
    initialized = []
    monkeypatch.setattr(main.retrieval_service, "init_retrieval", lambda *args: initialized.append(args))
    if valid:
        await main.initialize_dependencies(SimpleNamespace(state=SimpleNamespace(retrieval_mode="legacy")))
        assert initialized == [()]
    else:
        with pytest.raises(RuntimeError):
            await main.initialize_dependencies(SimpleNamespace(state=SimpleNamespace(retrieval_mode="legacy")))
        assert not initialized
    client.scroll.assert_not_awaited()
    client.close.assert_awaited_once()
