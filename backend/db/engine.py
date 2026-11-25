"""
engine.py — Database engine & session management for PostgreSQL (Async).
If DATABASE_URL is not set, all database features will gracefully be disabled.
"""

from typing import AsyncGenerator
import asyncio
from sqlalchemy.ext.asyncio import create_async_engine, AsyncEngine, AsyncSession, async_sessionmaker
from core.config import get_settings
from core.logging import setup_logger

logger = setup_logger("Database")

engine: AsyncEngine | None = None
AsyncSessionLocal: async_sessionmaker[AsyncSession] | None = None
_retiring_pools = {}


def is_db_enabled() -> bool:
    """Return True if PostgreSQL engine is initialized and available."""
    return engine is not None and AsyncSessionLocal is not None


def init_db() -> bool:
    """Initialize DB engine if database_url is provided in environment/settings."""
    global engine, AsyncSessionLocal
    if is_db_enabled():
        return True
    settings = get_settings()
    db_url = settings.async_database_url

    if not db_url:
        logger.info("DATABASE_URL not set — Enterprise PostgreSQL Observability disabled.")
        return False

    try:
        engine = create_async_engine(
            db_url,
            echo=False,
            hide_parameters=True,
            pool_pre_ping=True,
            pool_size=5,
            max_overflow=0,
            pool_timeout=3,
            # Neon requires SSL; sslmode=require is stripped from async URL
            # (asyncpg uses connect_args instead of URL params for SSL)
            connect_args={"ssl": settings.database_ssl},
        )
        AsyncSessionLocal = async_sessionmaker(
            bind=engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )
        logger.info("PostgreSQL Async Engine initialized successfully.")
        return True
    except Exception as e:
        logger.error("PostgreSQL initialization failed error_type=%s", type(e).__name__)
        engine = None
        AsyncSessionLocal = None
        return False


async def check_db() -> None:
    """Probe connectivity and the ownership schema before admitting inference."""
    from sqlalchemy import text
    if engine is None:
        raise RuntimeError("Storage is not initialized")
    async with engine.connect() as connection:
        await connection.execute(text("SELECT request_id, status, reserved_tokens FROM chat_messages LIMIT 0"))
        await connection.execute(text("SELECT reserved_tokens FROM token_budgets LIMIT 0"))


async def dispose_db():
    """Dispose connection pool on app shutdown."""
    global engine, AsyncSessionLocal
    owned = engine
    engine = None
    AsyncSessionLocal = None
    if owned is not None:
        logger.info("Closing PostgreSQL connection pool...")
        _retiring_pools[id(owned)] = (owned, asyncio.create_task(owned.dispose()))
    cancelled = None
    for key in tuple(_retiring_pools):
        current = _retiring_pools.get(key)
        if current is None:
            continue
        retired, task = current
        if task.done() and (task.cancelled() or task.exception() is not None):
            task = asyncio.create_task(retired.dispose())
            _retiring_pools[key] = (retired, task)
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError as exc:
                cancelled = exc
        task.result()  # Failed cleanup stays owned for the next dispose_db call.
        if _retiring_pools.get(key, (None, None))[1] is task:
            _retiring_pools.pop(key)
        logger.info("PostgreSQL connection pool closed.")
    if cancelled is not None:
        raise cancelled


async def get_db() -> AsyncGenerator[AsyncSession | None, None]:
    """FastAPI dependency yielding an async DB session (or None if DB is disabled)."""
    if AsyncSessionLocal is None:
        yield None
        return

    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()
