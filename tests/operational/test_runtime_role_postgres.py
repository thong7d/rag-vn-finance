"""Verify actual application SQL with a non-owner runtime role on a disposable schema."""
import secrets
import uuid
from pathlib import Path

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import db.engine as database
from db.models import UserFeedback
from services.audit_logger import get_session_messages, save_feedback
from services.request_store import begin_request, complete_request, fail_request
from tests.integration.test_history_ownership import history_db as history_db, OWNER_A


async def test_runtime_role_can_serve_but_cannot_ddl_or_delete(history_db, monkeypatch):
    assert history_db.engine.dialect.name == 'postgresql'
    assert history_db.engine.url.database == 'finance_test'
    schema = history_db.engine.sync_engine.get_execution_options()['schema_translate_map'][None]
    assert schema.startswith('platform_ownership_') and schema.replace('_','').isalnum()
    role, password = 'runtime_' + uuid.uuid4().hex, secrets.token_hex(24)
    created, runtime = False, None
    try:
        async with history_db.engine.begin() as connection:
            await connection.execute(text(f'CREATE ROLE "{role}" LOGIN PASSWORD \'{password}\''))
            await connection.execute(text(f'ALTER ROLE "{role}" IN DATABASE finance_test SET search_path TO "{schema}"'))
            policy = (Path(__file__).resolve().parents[2] / 'ops/postgres/runtime-grants.sql').read_text(encoding='utf-8')
            policy = policy.replace(':"schema"', f'"{schema}"').replace(':"runtime_role"', f'"{role}"')
            for statement in policy.split(';'):
                if statement.strip():
                    await connection.execute(text(statement))
        created = True
        runtime = create_async_engine(history_db.engine.url.set(username=role,password=password),
                                      connect_args={'ssl':False}, hide_parameters=True)
        monkeypatch.setattr(database, 'engine', runtime)
        monkeypatch.setattr(database, 'AsyncSessionLocal', async_sessionmaker(runtime, expire_on_commit=False))
        session_id, message_id = str(uuid.uuid4()), str(uuid.uuid4())
        await begin_request(session_id=session_id, user_id=OWNER_A, message_id=message_id,
                            request_id=str(uuid.uuid4()), question='Restricted runtime proof',
                            decompose=False, token_reservation=100)
        await complete_request(message_id=message_id, answer='Committed role proof', model='fixture',
                               latency_ms=1, sources=[], sub_queries=None)
        await save_feedback(message_id, OWNER_A, 'up', comment='Initial comment')
        await save_feedback(message_id, OWNER_A, 'down', comment='Edited comment')
        async with database.AsyncSessionLocal() as session:
            feedback = await session.scalar(select(UserFeedback).where(UserFeedback.message_id == message_id))
            assert feedback.vote == 'down' and feedback.comment == 'Edited comment'
        terminal_ids = {}
        for status in ('failed', 'cancelled'):
            key = str(uuid.uuid4())
            await begin_request(session_id=session_id, user_id=OWNER_A, message_id=key,
                                request_id=str(uuid.uuid4()), question='Runtime failure proof',
                                decompose=False, token_reservation=100)
            await fail_request(message_id=key, status=status, error_code='FIXTURE_FAILURE', latency_ms=1)
            terminal_ids[key] = status
        messages = await get_session_messages(session_id, OWNER_A)
        assert messages[0]['answer'] == 'Committed role proof' and messages[0]['status'] == 'succeeded'
        assert all({row['message_id']:row['status'] for row in messages}[key] == status
                   for key,status in terminal_ids.items())
        for statement in (f'CREATE TABLE "{schema}".forbidden_ddl (id int)',
                          f'UPDATE "{schema}".chat_sessions SET owner_verified = false WHERE id = \'{session_id}\'',
                          f'UPDATE "{schema}".chat_sessions SET user_id = \'another-owner\' WHERE id = \'{session_id}\'',
                          f'DELETE FROM "{schema}".chat_messages WHERE id = \'{message_id}\''):
            with pytest.raises(DBAPIError) as denied:
                async with runtime.begin() as connection:
                    await connection.execute(text(statement))
            assert denied.value.orig.sqlstate == '42501'
        assert (await get_session_messages(session_id, OWNER_A))[0]['message_id'] == message_id
    finally:
        if runtime is not None:
            await runtime.dispose()
        if created:
            async with history_db.engine.begin() as connection:
                await connection.execute(text(f'DROP OWNED BY "{role}"'))
                await connection.execute(text(f'DROP ROLE "{role}"'))
