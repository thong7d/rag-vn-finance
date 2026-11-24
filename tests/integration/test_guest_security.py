"""HTTP-boundary regressions for server-issued guest identity and admin access.

These tests use ASGITransport without lifespan, so no retrieval startup runs.
Database boundaries are replaced; database ownership constraints are tested
separately. Local .env files are explicitly excluded from settings loading.
"""

import importlib
import time

from itsdangerous import TimestampSigner
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from core import config


SESSION_ID = "7f02f95d-e39f-43d3-b1b7-25dc3df672a4"
MESSAGE_ID = "95af5cf0-723a-47bd-94ed-4f83c9976da9"
VICTIM_ID = "guest:ef2f848d-c36e-4d85-a1d9-fc2ab52330ab"
ADMIN_KEY = "test-admin-secret"


@pytest.fixture
def security_app(monkeypatch):
    # Do this before importing the app: services may obtain settings at import.
    monkeypatch.setitem(config.Settings.model_config, "env_file", None)
    monkeypatch.setenv("SESSION_SECRET", "test-session-secret-with-at-least-32-characters")
    monkeypatch.setenv("ENVIRONMENT", "test")
    monkeypatch.setenv("ADMIN_API_KEY", ADMIN_KEY)
    monkeypatch.setenv("ALLOWED_ORIGINS", "http://testserver")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    config.get_settings.cache_clear()

    main = importlib.import_module("main")
    sessions = importlib.import_module("routers.sessions")
    feedback = importlib.import_module("routers.feedback")
    admin = importlib.import_module("routers.admin")
    ask = importlib.import_module("routers.ask")

    async def list_sessions(user_id, limit=20, offset=0):
        return [{"id": SESSION_ID, "user_id": user_id}]

    async def list_messages(session_id, user_id=None, limit=100, offset=0):
        return [{"id": MESSAGE_ID, "session_id": session_id, "user_id": user_id}]

    async def submit_feedback(message_id, user_id, vote, comment=None):
        return {"ok": True, "user_id": user_id, "message_id": message_id, "vote": vote}

    async def fake_pipeline(*args, **kwargs):
        yield 'event: done\ndata: {"full_answer": "test answer"}\n\n'

    session_lookup = AsyncMock(side_effect=list_sessions)
    message_lookup = AsyncMock(side_effect=list_messages)
    feedback_write = AsyncMock(side_effect=submit_feedback)
    monkeypatch.setattr(sessions, "get_user_sessions", session_lookup)
    monkeypatch.setattr(sessions, "get_session_messages", message_lookup)
    monkeypatch.setattr(feedback, "save_feedback", feedback_write)
    monkeypatch.setattr(admin, "get_admin_metrics", AsyncMock(return_value={"total": 0}))
    monkeypatch.setattr(ask, "_run_pipeline", fake_pipeline)

    yield SimpleNamespace(
        app=main.create_app(),
        create_app=main.create_app,
        session_lookup=session_lookup,
        message_lookup=message_lookup,
        feedback_write=feedback_write,
    )
    config.get_settings.cache_clear()


def client_for(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="https://testserver",
    )


PROTECTED_GUEST_REQUESTS = [
    ("GET", f"/api/sessions?user_id={VICTIM_ID}", None),
    ("GET", f"/api/sessions/{SESSION_ID}/messages", None),
    ("POST", "/api/feedback", {
        "message_id": MESSAGE_ID, "user_id": VICTIM_ID, "vote": "up",
    }),
    ("POST", "/api/ask", {
        "question": "What was the revenue?", "session_id": SESSION_ID, "user_id": VICTIM_ID,
    }),
]


@pytest.mark.asyncio
async def test_identity_bootstrap_sets_httponly_cookie_and_is_idempotent(security_app):
    async with client_for(security_app.app) as client:
        first = await client.post("/api/identity")
        assert first.status_code == 200
        identity = first.json()
        assert identity["new_identity"] is True
        assert identity["user_id"].startswith("guest:")
        uuid.UUID(identity["user_id"].removeprefix("guest:"))
        assert client.cookies.get("rag_guest")
        set_cookie = first.headers.get("set-cookie", "").lower()
        assert "httponly" in set_cookie
        assert "samesite=" in set_cookie
        assert "path=/" in set_cookie

        second = await client.post("/api/identity")
        assert second.status_code == 200
        assert second.json() == {
            "user_id": identity["user_id"], "new_identity": False,
        }


@pytest.mark.asyncio
async def test_production_identity_cookie_is_secure(security_app, monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    config.get_settings.cache_clear()

    async with client_for(security_app.create_app()) as client:
        response = await client.post("/api/identity")

    assert response.status_code == 200
    attributes = response.headers.get("set-cookie", "").lower().split(";")
    assert any(attribute.strip() == "secure" for attribute in attributes)


@pytest.mark.asyncio
@pytest.mark.parametrize("method,path,payload", PROTECTED_GUEST_REQUESTS)
async def test_client_supplied_user_id_cannot_bypass_missing_cookie(
    security_app, method, path, payload,
):
    async with client_for(security_app.app) as client:
        response = await client.request(method, path, json=payload)

    assert response.status_code == 401
    security_app.session_lookup.assert_not_awaited()
    security_app.message_lookup.assert_not_awaited()
    security_app.feedback_write.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("method,path,payload", PROTECTED_GUEST_REQUESTS)
async def test_unsigned_guest_cookie_is_rejected(security_app, method, path, payload):
    async with client_for(security_app.app) as client:
        client.cookies.set("rag_guest", VICTIM_ID)
        response = await client.request(method, path, json=payload)

    assert response.status_code == 401
    security_app.session_lookup.assert_not_awaited()
    security_app.message_lookup.assert_not_awaited()
    security_app.feedback_write.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("method,path,payload", PROTECTED_GUEST_REQUESTS)
async def test_expired_signed_cookie_is_rejected(security_app, monkeypatch, method, path, payload):
    from core.security import _serializer

    expired_at = int(time.time()) - config.get_settings().session_ttl_seconds - 1
    with monkeypatch.context() as clock:
        clock.setattr(TimestampSigner, "get_timestamp", lambda _self: expired_at)
        cookie = _serializer().dumps({"v": 1, "guest_id": str(uuid.uuid4())})

    async with client_for(security_app.app) as client:
        client.cookies.set("rag_guest", cookie)
        response = await client.request(method, path, json=payload)

    assert response.status_code == 401
    security_app.session_lookup.assert_not_awaited()
    security_app.message_lookup.assert_not_awaited()
    security_app.feedback_write.assert_not_awaited()


@pytest.mark.asyncio
async def test_tampering_with_a_server_issued_cookie_invalidates_it(security_app):
    async with client_for(security_app.app) as client:
        bootstrap = await client.post("/api/identity")
        assert bootstrap.status_code == 200
        signed_cookie = client.cookies.get("rag_guest")
        assert signed_cookie
        # Change a character in the authenticated payload without knowing its key.
        replacement = "a" if signed_cookie[0] != "a" else "b"
        client.cookies.clear()
        client.cookies.set("rag_guest", replacement + signed_cookie[1:])

        response = await client.get("/api/sessions", params={"user_id": VICTIM_ID})

    assert response.status_code == 401
    security_app.session_lookup.assert_not_awaited()


@pytest.mark.asyncio
async def test_session_list_uses_server_identity_and_ignores_query_user_id(security_app):
    async with client_for(security_app.app) as client:
        bootstrap = await client.post("/api/identity")
        assert bootstrap.status_code == 200
        owner = bootstrap.json()["user_id"]

        response = await client.get("/api/sessions", params={"user_id": VICTIM_ID})

    assert response.status_code == 200
    assert response.json()["sessions"][0]["user_id"] == owner
    assert owner != VICTIM_ID


@pytest.mark.asyncio
async def test_session_list_requires_no_browser_user_id(security_app):
    async with client_for(security_app.app) as client:
        bootstrap = await client.post("/api/identity")
        assert bootstrap.status_code == 200
        owner = bootstrap.json()["user_id"]

        response = await client.get("/api/sessions")

    assert response.status_code == 200
    assert response.json()["sessions"][0]["user_id"] == owner


@pytest.mark.asyncio
async def test_message_lookup_receives_authenticated_owner(security_app):
    async with client_for(security_app.app) as client:
        bootstrap = await client.post("/api/identity")
        assert bootstrap.status_code == 200
        owner = bootstrap.json()["user_id"]

        response = await client.get(f"/api/sessions/{SESSION_ID}/messages")

    assert response.status_code == 200
    assert response.json()["messages"][0]["user_id"] == owner


@pytest.mark.parametrize('path', ['/api/sessions', f'/api/sessions/{SESSION_ID}/messages'])
@pytest.mark.parametrize('params', [{'limit': 0}, {'limit': 101}, {'offset': -1}, {'offset': 10001}])
async def test_history_pagination_rejects_out_of_bounds_before_storage(security_app, path, params):
    async with client_for(security_app.app) as client:
        assert (await client.post('/api/identity')).status_code == 200
        assert (await client.get(path, params=params)).status_code == 422
    security_app.session_lookup.assert_not_awaited()
    security_app.message_lookup.assert_not_awaited()


async def test_history_pagination_passes_only_authenticated_owner(security_app):
    async with client_for(security_app.app) as client:
        owner = (await client.post('/api/identity')).json()['user_id']
        params = {'limit': 3, 'offset': 7, 'user_id': VICTIM_ID}
        assert (await client.get('/api/sessions', params=params)).status_code == 200
        assert (await client.get(f'/api/sessions/{SESSION_ID}/messages', params=params)).status_code == 200
    security_app.session_lookup.assert_awaited_once_with(user_id=owner, limit=3, offset=7)
    security_app.message_lookup.assert_awaited_once_with(session_id=SESSION_ID, user_id=owner, limit=3, offset=7)


@pytest.mark.parametrize('params,limit,offset', [({}, None, 0), ({'limit': 100, 'offset': 10000}, 100, 10000)])
async def test_history_pagination_defaults_and_maximums(security_app, params, limit, offset):
    async with client_for(security_app.app) as client:
        owner = (await client.post('/api/identity')).json()['user_id']
        assert (await client.get('/api/sessions', params=params)).status_code == 200
        assert (await client.get(f'/api/sessions/{SESSION_ID}/messages', params=params)).status_code == 200
    security_app.session_lookup.assert_awaited_once_with(user_id=owner, limit=limit or 20, offset=offset)
    security_app.message_lookup.assert_awaited_once_with(session_id=SESSION_ID, user_id=owner, limit=limit or 100, offset=offset)


@pytest.mark.asyncio
async def test_feedback_uses_cookie_owner_without_a_browser_user_id(security_app):
    async with client_for(security_app.app) as client:
        bootstrap = await client.post("/api/identity")
        assert bootstrap.status_code == 200
        owner = bootstrap.json()["user_id"]

        response = await client.post(
            "/api/feedback", json={"message_id": MESSAGE_ID, "vote": "up"},
        )

    assert response.status_code == 200
    assert response.json()["user_id"] == owner


@pytest.mark.asyncio
async def test_feedback_cannot_impersonate_another_user_from_its_body(security_app):
    async with client_for(security_app.app) as client:
        bootstrap = await client.post("/api/identity")
        assert bootstrap.status_code == 200
        owner = bootstrap.json()["user_id"]

        response = await client.post("/api/feedback", json={
            "message_id": MESSAGE_ID, "vote": "up", "user_id": VICTIM_ID,
        })

    # Strict rejection and compatibility-mode ignoring of this obsolete field
    # are both safe; successful writes must always use the signed identity.
    if response.status_code == 422:
        security_app.feedback_write.assert_not_awaited()
    else:
        assert response.status_code == 200
        assert response.json()["user_id"] == owner
        assert response.json()["user_id"] != VICTIM_ID


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/api/admin/metrics", "/metrics"])
@pytest.mark.parametrize("authorization", [None, "Bearer incorrect", ADMIN_KEY])
async def test_admin_metrics_require_the_correct_bearer_credential(
    security_app, path, authorization,
):
    headers = {} if authorization is None else {"Authorization": authorization}
    async with client_for(security_app.app) as client:
        response = await client.get(path, headers=headers)

    assert response.status_code in {401, 403}


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/api/admin/metrics", "/metrics"])
async def test_correct_admin_bearer_can_read_metrics(security_app, path):
    async with client_for(security_app.app) as client:
        response = await client.get(path, headers={"Authorization": f"Bearer {ADMIN_KEY}"})

    assert response.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/api/admin/metrics", "/metrics"])
async def test_absent_admin_configuration_fails_closed(
    security_app, monkeypatch, path,
):
    monkeypatch.setenv("ADMIN_API_KEY", "")
    config.get_settings.cache_clear()
    async with client_for(security_app.create_app()) as client:
        response = await client.get(path)

    assert response.status_code in {401, 403, 503}


@pytest.mark.asyncio
async def test_untrusted_origin_cannot_bootstrap_a_guest_cookie(security_app):
    async with client_for(security_app.app) as client:
        response = await client.post(
            "/api/identity", headers={"Origin": "https://untrusted.example"},
        )

    assert response.status_code == 403
    assert "rag_guest=" not in response.headers.get("set-cookie", "")
    assert response.headers.get("access-control-allow-origin") != "https://untrusted.example"


@pytest.mark.asyncio
async def test_allowed_origin_can_bootstrap_a_guest_cookie(security_app):
    async with client_for(security_app.app) as client:
        response = await client.post(
            "/api/identity", headers={"Origin": "http://testserver"},
        )

    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://testserver"
    assert response.headers.get("access-control-allow-credentials") == "true"
