"""Deterministic local-only app for real-browser SSE regression tests.

The HTTP routers, signed cookies, ownership queries, audit writes, and SSE
orchestration are production code. Only retrieval/provider boundaries and the
startup lifecycle are replaced. Never deploy this module.
"""

import asyncio
import importlib
import json
import os
from contextlib import asynccontextmanager
from types import SimpleNamespace

from fastapi import FastAPI
from sqlalchemy import event
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from core import config


config.Settings.model_config["env_file"] = None
os.environ.update({
    "ENVIRONMENT": "test",
    "SESSION_SECRET": "browser-test-session-secret-longer-than-32-characters",
    "ALLOWED_ORIGINS": "http://127.0.0.1:15173",
    "GEMINI_API_KEY": "test-gemini-key",
    "GEMINI_API_KEY_2": "",
    "MISTRAL_API_KEY": "test-mistral-key",
    "ADMIN_API_KEY": "test-admin-key",
})
config.get_settings.cache_clear()

main = importlib.import_module("main")
db_engine = importlib.import_module("db.engine")
models = importlib.import_module("db.models")
retrieval = importlib.import_module("services.retrieval")
generation = importlib.import_module("services.generation")

STATE = {
    "run_id": os.environ.get("BROWSER_TEST_RUN_ID", ""),
    "observed_asks": [],
    "active_streams": 0,
    "active_slow_streams": 0,
    "streams_opened": 0,
    "streams_closed": 0,
}
FALLBACK_ATTEMPTS = {}


class BrowserStream:
    def __init__(self, *, mode):
        self.mode = mode
        self.index = 0
        self.closed = False
        STATE["active_streams"] += 1
        STATE["streams_opened"] += 1
        if mode == "slow":
            STATE["active_slow_streams"] += 1

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.closed:
            raise StopAsyncIteration
        self.index += 1
        if self.mode == "failed_attempt":
            if self.index == 1:
                return self._chunk("FIRST_PART")
            raise RuntimeError("intentional local provider failure")
        if self.mode == "slow":
            if self.index == 1:
                return self._chunk("OLD_PARTIAL")
            if self.index == 2:
                await asyncio.sleep(30)
                return self._chunk("OLD_TAIL")
            raise StopAsyncIteration
        if self.index == 1:
            return self._chunk("FINAL" if self.mode == "fallback_success" else "STABLE ANSWER")
        raise StopAsyncIteration

    @staticmethod
    def _chunk(text):
        return SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=text))]
        )

    async def close(self):
        if not self.closed:
            self.closed = True
            STATE["active_streams"] -= 1
            STATE["streams_closed"] += 1
            if self.mode == "slow":
                STATE["active_slow_streams"] -= 1


class BrowserClient:
    def __init__(self, **_):
        self.chat = SimpleNamespace(completions=self)

    async def create(self, *, messages, **_):
        prompt = messages[-1]["content"].lower()
        if "fallback" in prompt:
            attempt = FALLBACK_ATTEMPTS.get(prompt, 0)
            FALLBACK_ATTEMPTS[prompt] = attempt + 1
            mode = "failed_attempt" if attempt == 0 else "fallback_success"
        elif "slow" in prompt:
            mode = "slow"
        else:
            mode = "stable"
        return BrowserStream(mode=mode)

    async def close(self):
        return None


class ObserveAskRequests:
    """Observe request payloads without consuming or changing the ASGI stream."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/api/ask":
            await self.app(scope, receive, send)
            return
        parts = []

        async def observed_receive():
            message = await receive()
            if message["type"] == "http.request":
                parts.append(message.get("body", b""))
                if not message.get("more_body", False):
                    payload = json.loads(b"".join(parts))
                    STATE["observed_asks"].append({
                        "question": payload.get("question"),
                        "session_id": payload.get("session_id"),
                    })
            return message

        await self.app(scope, observed_receive, send)


@asynccontextmanager
async def browser_lifespan(app: FastAPI):
    db_path = os.environ["BROWSER_TEST_DB"].replace("\\", "/")
    engine = create_async_engine("sqlite+aiosqlite:///" + db_path)

    @event.listens_for(engine.sync_engine, "connect")
    def foreign_keys(connection, _):
        connection.execute("PRAGMA foreign_keys=ON")

    db_engine.engine = engine
    db_engine.AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(models.Base.metadata.create_all)
    app.state.ready = True
    app.state.startup_error = None
    try:
        yield
    finally:
        await engine.dispose()
        db_engine.engine = None
        db_engine.AsyncSessionLocal = None


# Boundary fakes deliberately leave authorize_session and all audit SQL intact.
retrieval.dense_retrieve = lambda *_: [("browser-chunk", 1.0)]
retrieval.sparse_retrieve = lambda *_: [("browser-chunk", 1.0)]
retrieval.fuse_and_rerank = lambda *_: [{
    "chunk_id": "browser-chunk",
    "text": "A fixed financial fact used by browser tests.",
    "title": "Local browser fixture",
    "url": "https://example.invalid/browser-fixture",
    "score": 1.0,
}]
generation.AsyncOpenAI = BrowserClient

main.lifespan = browser_lifespan
app = main.create_app()
app.add_middleware(ObserveAskRequests)


@app.get("/test/state")
async def browser_state():
    return STATE


if not any(getattr(route, "path", None) == "/readyz" for route in app.routes):
    @app.get("/readyz")
    async def browser_readiness():
        return {"status": "ready"}
