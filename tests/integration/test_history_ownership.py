"""Database-backed regression tests for guest history ownership.

Each test uses a fresh SQLite database with real ORM queries and constraints.
No app lifecycle, settings loading, local .env files, or external service runs.
"""

from datetime import datetime, timezone
import os
import uuid
from types import SimpleNamespace

import pytest
import pytest_asyncio
from fastapi import HTTPException
from sqlalchemy import event, func, select
from sqlalchemy.schema import CreateSchema, DropSchema
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import db.engine as db_engine
from db.models import Base, ChatMessage, ChatSession, UserFeedback
from services import audit_logger


OWNER_A = "guest:52dc4a93-aa28-4fbb-b98f-cd90b160b481"


async def test_session_list_storage_failure_does_not_log_credentials(monkeypatch, caplog):
    sensitive = "postgresql://private-user:private-password@private-host/db"
    monkeypatch.setattr(db_engine, "is_db_enabled", lambda: True)
    def unavailable():
        raise RuntimeError(sensitive)
    monkeypatch.setattr(db_engine, "AsyncSessionLocal", unavailable)
    assert await audit_logger.get_user_sessions(OWNER_A) == []
    assert sensitive not in caplog.text
    assert "RuntimeError" in caplog.text
OWNER_B = "guest:0b5a5b7b-79e6-4cf0-aea7-4c03ac1cdd23"
SESSION_A = "2243aca5-92ea-4daa-8f7c-5655a674215e"
SESSION_B = "4dac9e79-76bc-49b1-8e8a-727a4c1c6287"
LEGACY_A = "369c7701-0352-423f-9422-54a12d1bac3e"
LEGACY_B = "753f8a34-4988-4914-8b40-e99e7d170485"
EMPTY_A = "26f8d307-1123-41bf-9f60-cf361700b6dc"
MISSING_SESSION = "d3212ce1-86a1-4c10-947b-7811a9455608"
MESSAGE_A = "59e2e2f6-8751-44f6-9b23-672876316f39"
MESSAGE_B = "dbedb5cc-cc82-4aae-b1e8-d5fc66f7743b"
LEGACY_MESSAGE_A = "14c2eb21-35d3-4844-afac-6ffdc2489932"
LEGACY_MESSAGE_B = "c46da57d-4164-4fab-aeea-0a43f0f9751c"
MISSING_MESSAGE = "fdbadeaf-9b23-4553-8ccc-dcd253af596e"


@pytest_asyncio.fixture
async def history_db(monkeypatch, tmp_path):
    from core.config import Settings, get_settings
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    get_settings.cache_clear()
    database_url = os.environ.get("HISTORY_TEST_DATABASE_URL", "sqlite+aiosqlite:///" + (tmp_path / "ownership.sqlite").as_posix())
    postgres = database_url.startswith("postgresql")
    schema = "platform_ownership_" + uuid.uuid4().hex if postgres else None
    options = {"execution_options": {"schema_translate_map": {None: schema}}, "connect_args": {"ssl": False}} if postgres else {}
    engine = create_async_engine(database_url, **options)
    if postgres:
        assert engine.url.database == "finance_test", "Only the isolated test database may be used"
        assert engine.url.host in {"127.0.0.1", "localhost", "postgres"}
    if not postgres:
        @event.listens_for(engine.sync_engine, "connect")
        def enable_foreign_keys(connection, _):
            connection.execute("PRAGMA foreign_keys=ON")
    created = False
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(db_engine, "engine", engine)
    monkeypatch.setattr(db_engine, "AsyncSessionLocal", factory)

    try:
        async with engine.begin() as connection:
            if schema:
                await connection.execute(CreateSchema(schema))
                created = True
            else:
                await connection.exec_driver_sql("PRAGMA foreign_keys=ON")
            await connection.run_sync(Base.metadata.create_all)

        async with factory() as session:
            rows = [
                (SESSION_A, OWNER_A, True, 1),
                (SESSION_B, OWNER_B, True, 2),
                (LEGACY_A, OWNER_A, False, 3),
                (LEGACY_B, OWNER_B, False, 4),
                (EMPTY_A, OWNER_A, True, 5),
            ]
            for session_id, owner, verified, day in rows:
                session.add(ChatSession(
                    id=session_id,
                    user_id=owner,
                    owner_verified=verified,
                    first_question=f"Original question for {session_id}",
                    created_at=datetime(2025, 1, day, tzinfo=timezone.utc),
                    updated_at=datetime(2025, 1, day, tzinfo=timezone.utc),
                ))
            await session.flush()
            for message_id, session_id in [
                (MESSAGE_A, SESSION_A),
                (MESSAGE_B, SESSION_B),
                (LEGACY_MESSAGE_A, LEGACY_A),
                (LEGACY_MESSAGE_B, LEGACY_B),
            ]:
                session.add(ChatMessage(
                    id=message_id,
                    session_id=session_id,
                    question=f"Private question for {session_id}",
                    answer=f"Private answer for {session_id}",
                    decompose_enabled=False,
                    source_count=0,
                ))
            await session.commit()

        yield SimpleNamespace(engine=engine, factory=factory)
    finally:
        if schema and created:
            async with engine.begin() as connection:
                await connection.execute(DropSchema(schema, cascade=True))
        await engine.dispose()
        get_settings.cache_clear()


@pytest.mark.asyncio
@pytest.mark.parametrize("owner,expected_ids", [
    (OWNER_A, {SESSION_A, EMPTY_A}),
    (OWNER_B, {SESSION_B}),
])
async def test_session_listing_excludes_foreign_and_unverified_history(
    history_db, owner, expected_ids,
):
    sessions = await audit_logger.get_user_sessions(user_id=owner)

    assert {session["session_id"] for session in sessions} == expected_ids


@pytest.mark.asyncio
async def test_session_limit_applies_after_ownership_and_verification_filter(history_db):
    sessions = await audit_logger.get_user_sessions(user_id=OWNER_A, limit=1)

    assert [session["session_id"] for session in sessions] == [EMPTY_A]


@pytest.mark.asyncio
async def test_verified_owner_can_read_its_messages(history_db):
    messages = await audit_logger.get_session_messages(
        session_id=SESSION_A, user_id=OWNER_A,
    )

    assert [message["message_id"] for message in messages] == [MESSAGE_A]
    assert messages[0]["answer"] == f"Private answer for {SESSION_A}"


@pytest.mark.asyncio
async def test_verified_empty_session_returns_empty_history(history_db):
    messages = await audit_logger.get_session_messages(
        session_id=EMPTY_A, user_id=OWNER_A,
    )

    assert messages == []


async def test_session_pagination_remains_owner_scoped(history_db):
    async with history_db.factory() as session:
        for session_id in (SESSION_A, EMPTY_A):
            row = await session.get(ChatSession, session_id)
            row.updated_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
        await session.commit()
    all_rows = await audit_logger.get_user_sessions(OWNER_A)
    assert [row['session_id'] for row in all_rows] == sorted([SESSION_A, EMPTY_A], reverse=True)
    pages = [await audit_logger.get_user_sessions(OWNER_A, limit=1, offset=i)
             for i in range(len(all_rows) + 1)]
    assert [row for page in pages for row in page] == all_rows
    assert pages[-1] == []


async def test_message_pagination_keeps_stable_order_for_equal_timestamps(history_db):
    async with history_db.factory() as session:
        existing = await session.get(ChatMessage, MESSAGE_A)
        existing.created_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
        session.add_all([ChatMessage(id=str(uuid.uuid4()), session_id=SESSION_A,
                                    question='Pagination fixture', answer='',
                                    created_at=existing.created_at) for _ in range(3)])
        await session.commit()
    rows = await audit_logger.get_session_messages(SESSION_A, OWNER_A)
    pages = [await audit_logger.get_session_messages(SESSION_A, OWNER_A, limit=1, offset=i)
             for i in range(5)]
    assert [row for page in pages for row in page] == rows
    assert [row['message_id'] for row in rows] == sorted(row['message_id'] for row in rows)
    with pytest.raises(HTTPException) as denied:
        await audit_logger.get_session_messages(SESSION_B, OWNER_A, limit=1, offset=1)
    assert denied.value.status_code == 404


@pytest.mark.parametrize('session_id', [SESSION_B, LEGACY_A, LEGACY_B, MISSING_SESSION])
async def test_denied_message_page_never_queries_messages(history_db, session_id):
    statements = []
    def record(_connection, _cursor, statement, _parameters, _context, _many):
        statements.append(statement.lower())
    event.listen(history_db.engine.sync_engine, 'before_cursor_execute', record)
    try:
        with pytest.raises(HTTPException) as denied:
            await audit_logger.get_session_messages(session_id, OWNER_A, limit=1, offset=7)
        assert denied.value.status_code == 404
        assert not any('chat_messages' in statement for statement in statements)
    finally:
        event.remove(history_db.engine.sync_engine, 'before_cursor_execute', record)


@pytest.mark.asyncio
@pytest.mark.parametrize("session_id", [SESSION_B, LEGACY_A, LEGACY_B, MISSING_SESSION])
async def test_foreign_legacy_and_missing_history_are_not_found(history_db, session_id):
    with pytest.raises(HTTPException) as caught:
        await audit_logger.get_session_messages(session_id=session_id, user_id=OWNER_A)

    assert caught.value.status_code == 404


@pytest.mark.asyncio
async def test_verified_owner_can_create_and_update_its_feedback(history_db):
    result = await audit_logger.save_feedback(
        message_id=MESSAGE_A, user_id=OWNER_A, vote="up", comment="Helpful",
    )
    assert result["status"] == "ok"

    result = await audit_logger.save_feedback(
        message_id=MESSAGE_A, user_id=OWNER_A, vote="down", comment="Needs detail",
    )
    assert result["status"] == "ok"

    async with history_db.factory() as session:
        feedback = (await session.execute(select(UserFeedback))).scalars().all()
        assert len(feedback) == 1
        assert feedback[0].message_id == MESSAGE_A
        assert feedback[0].user_id == OWNER_A
        assert feedback[0].vote == "down"
        assert feedback[0].comment == "Needs detail"


@pytest.mark.asyncio
@pytest.mark.parametrize("message_id", [
    MESSAGE_B, LEGACY_MESSAGE_A, LEGACY_MESSAGE_B, MISSING_MESSAGE,
])
async def test_feedback_to_foreign_legacy_or_missing_messages_is_rejected_without_write(
    history_db, message_id,
):
    with pytest.raises(HTTPException) as caught:
        await audit_logger.save_feedback(
            message_id=message_id, user_id=OWNER_A, vote="up", comment="Unauthorized",
        )

    assert caught.value.status_code == 404
    async with history_db.factory() as session:
        count = await session.scalar(select(func.count()).select_from(UserFeedback))
        assert count == 0


@pytest.mark.asyncio
async def test_upsert_creates_a_verified_session_for_the_authenticated_owner(history_db):
    async with history_db.factory() as session:
        await audit_logger._upsert_session(
            session, MISSING_SESSION, OWNER_A, "First authenticated question",
        )
        await session.commit()

    async with history_db.factory() as session:
        created = await session.get(ChatSession, MISSING_SESSION)
        assert created is not None
        assert created.user_id == OWNER_A
        assert created.owner_verified is True
        assert created.first_question == "First authenticated question"


@pytest.mark.asyncio
async def test_upsert_can_touch_its_own_verified_session_without_reassigning_it(history_db):
    async with history_db.factory() as session:
        before = await session.get(ChatSession, SESSION_A)
        original_question = before.first_question
        original_updated_at = before.updated_at

    async with history_db.factory() as session:
        await audit_logger._upsert_session(session, SESSION_A, OWNER_A, "Next question")
        await session.commit()

    async with history_db.factory() as session:
        after = await session.get(ChatSession, SESSION_A)
        assert after.user_id == OWNER_A
        assert after.owner_verified is True
        assert after.first_question == original_question
        assert after.updated_at >= original_updated_at


@pytest.mark.asyncio
@pytest.mark.parametrize("session_id", [SESSION_B, LEGACY_A, LEGACY_B])
async def test_upsert_cannot_touch_or_claim_foreign_or_legacy_sessions(history_db, session_id):
    async with history_db.factory() as session:
        before = await session.get(ChatSession, session_id)
        snapshot = (
            before.user_id, before.owner_verified, before.first_question, before.updated_at,
        )

    async with history_db.factory() as session:
        with pytest.raises(HTTPException) as caught:
            await audit_logger._upsert_session(
                session, session_id, OWNER_A, "Attempt to claim this session",
            )
        assert caught.value.status_code == 404
        # Committing proves a denied attempt did not leave queued unauthorized
        # updates that would be persisted by its caller.
        await session.commit()

    async with history_db.factory() as session:
        after = await session.get(ChatSession, session_id)
        assert (
            after.user_id, after.owner_verified, after.first_question, after.updated_at,
        ) == snapshot


@pytest.mark.asyncio
async def test_authorize_session_accepts_its_verified_owner(history_db):
    authorize = getattr(audit_logger, "authorize_session")

    await authorize(session_id=SESSION_A, user_id=OWNER_A)


@pytest.mark.asyncio
async def test_authorize_session_allows_an_unused_id_by_default_without_creating_it(history_db):
    authorize = getattr(audit_logger, "authorize_session")

    await authorize(session_id=MISSING_SESSION, user_id=OWNER_A)

    async with history_db.factory() as session:
        assert await session.get(ChatSession, MISSING_SESSION) is None


@pytest.mark.asyncio
async def test_authorize_session_can_require_an_existing_session(history_db):
    authorize = getattr(audit_logger, "authorize_session")

    with pytest.raises(HTTPException) as caught:
        await authorize(
            session_id=MISSING_SESSION, user_id=OWNER_A, allow_missing=False,
        )
    assert caught.value.status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize("session_id", [SESSION_B, LEGACY_A, LEGACY_B])
async def test_authorize_session_denies_foreign_and_legacy_ids(history_db, session_id):
    authorize = getattr(audit_logger, "authorize_session")

    with pytest.raises(HTTPException) as caught:
        await authorize(session_id=session_id, user_id=OWNER_A, allow_missing=True)
    assert caught.value.status_code == 404
