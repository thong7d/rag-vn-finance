"""Run explicitly against the isolated local/CI PostgreSQL test database."""
import os
import uuid
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.schema import CreateSchema, DropSchema

from core.config import Settings, get_settings

pytestmark = pytest.mark.postgres


@pytest.mark.parametrize("seed_legacy", [False, True])
def test_fresh_and_legacy_upgrade_preserves_unverified_ownership(monkeypatch, seed_legacy):
    raw_url = os.environ["TEST_DATABASE_URL"]
    url = make_url(raw_url).set(drivername="postgresql+psycopg2")
    assert url.database == "finance_test", "Only the isolated finance_test database may be migrated"
    assert url.host in {"127.0.0.1", "localhost", "postgres"}
    schema = "platform_migration_" + uuid.uuid4().hex
    admin = create_engine(url)
    created = False
    try:
        with admin.begin() as connection:
            connection.execute(CreateSchema(schema))
            created = True
        scoped = url.update_query_dict({"options": "-csearch_path=" + schema})
        monkeypatch.setitem(Settings.model_config, "env_file", None)
        monkeypatch.setenv("DATABASE_MIGRATION_URL", scoped.render_as_string(hide_password=False))
        get_settings.cache_clear()
        root = Path(__file__).resolve().parents[2]
        cfg = Config(str(root / "backend/alembic.ini"))
        cfg.set_main_option("script_location", str(root / "backend/alembic"))
        command.upgrade(cfg, "001_initial_schema" if seed_legacy else "head")
        engine = create_engine(scoped)
        try:
            if seed_legacy:
                with engine.begin() as connection:
                    connection.execute(text("INSERT INTO chat_sessions (id, user_id) VALUES (:id, :owner)"),
                                       {"id": str(uuid.uuid4()), "owner": "unsigned-legacy-browser"})
            command.upgrade(cfg, "head")
            with engine.connect() as connection:
                if seed_legacy:
                    assert connection.scalar(text("SELECT owner_verified FROM chat_sessions")) is False
                assert connection.scalar(text("SELECT version_num FROM alembic_version")) == "002_verified_session_owners"
            command.check(cfg)
            # A second upgrade is idempotent and does not relabel legacy history.
            command.upgrade(cfg, "head")
            with engine.connect() as connection:
                assert connection.scalar(text("SELECT count(*) FROM chat_sessions")) == int(seed_legacy)
                if seed_legacy:
                    assert connection.scalar(text("SELECT owner_verified FROM chat_sessions")) is False
        finally:
            engine.dispose()
    finally:
        get_settings.cache_clear()
        if created:
            with admin.begin() as connection:
                connection.execute(DropSchema(schema, cascade=True))
        admin.dispose()
