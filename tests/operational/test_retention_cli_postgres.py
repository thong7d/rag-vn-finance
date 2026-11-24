"""Actual CLI subprocess against a restricted role in an isolated test schema."""
import asyncio
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import uuid

from sqlalchemy import text

from db.models import ChatSession
from tests.integration.test_history_ownership import history_db as history_db, SESSION_A, EMPTY_A


async def test_cli_preview_and_apply_with_restricted_cleanup_role(history_db):
    assert history_db.engine.dialect.name == 'postgresql', 'Requires isolated HISTORY_TEST_DATABASE_URL'
    assert history_db.engine.url.database == 'finance_test'
    schema = history_db.engine.sync_engine.get_execution_options()['schema_translate_map'][None]
    assert schema.startswith('platform_ownership_') and schema.replace('_','').isalnum()
    role, password = 'retention_' + uuid.uuid4().hex, secrets.token_hex(24)
    created = False
    try:
        async with history_db.engine.begin() as connection:
            await connection.execute(text(f'CREATE ROLE "{role}" LOGIN PASSWORD \'{password}\''))
            created = True
            await connection.execute(text(f'ALTER ROLE "{role}" IN DATABASE finance_test SET search_path TO "{schema}"'))
            await connection.execute(text(f'GRANT USAGE ON SCHEMA "{schema}" TO "{role}"'))
            await connection.execute(text(f'GRANT SELECT, DELETE ON "{schema}".chat_sessions, "{schema}".chat_messages, "{schema}".user_feedbacks TO "{role}"'))
            await connection.execute(text(f'GRANT UPDATE (first_question, updated_at) ON "{schema}".chat_sessions TO "{role}"'))
            await connection.execute(text(f'GRANT UPDATE (id) ON "{schema}".chat_messages TO "{role}"'))
        env = dict(os.environ,
            RETENTION_DATABASE_URL=history_db.engine.url.set(username=role,password=password).render_as_string(hide_password=False),
            RETENTION_ALLOW_LOCAL_PLAINTEXT='1')
        root = Path(__file__).resolve().parents[2]
        async def invoke(args):
            result = await asyncio.to_thread(subprocess.run,
                [sys.executable, '-X', 'utf8', str(root/'backend/retention_cli.py'), *args],
                cwd=root, env=env, capture_output=True, text=True, timeout=30)
            assert result.returncode == 0, result.stderr
            assert password not in result.stdout + result.stderr
            return json.loads(result.stdout)
        preview = await invoke([])
        assert preview['dry_run'] and preview['questions'] == 3 and preview['sessions'] == 1
        async with history_db.factory() as session:
            assert (await session.get(ChatSession, SESSION_A)).first_question is not None
        applied = await invoke(['--apply'])
        assert not applied['dry_run'] and applied['questions'] == 3 and applied['sessions'] == 1
        async with history_db.factory() as session:
            assert (await session.get(ChatSession, SESSION_A)).first_question is None
            assert await session.get(ChatSession, EMPTY_A) is None
    finally:
        if created:
            async with history_db.engine.begin() as connection:
                await connection.execute(text(f'DROP OWNED BY "{role}"'))
                await connection.execute(text(f'DROP ROLE "{role}"'))
