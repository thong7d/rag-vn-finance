"""FastAPI entry point with tracked, fail-closed dependency initialization."""
import asyncio
from contextlib import asynccontextmanager, suppress

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator
from qdrant_client import AsyncQdrantClient

from core.admission import AdmissionController
from core.body_limit import BodyLimitMiddleware
from core.config import get_settings
from core.logging import setup_logger
from core.security import require_admin
from db.engine import check_db, dispose_db, init_db
from routers.admin import router as admin_router
from routers.ask import router as ask_router
from routers.feedback import router as feedback_router
from routers.identity import router as identity_router
from routers.sessions import router as sessions_router
from services import retrieval as retrieval_service
from services.sqlite_loader import get_sqlite_path
from services.release_lifespan import create_runtime_initializer
from services.release_runtime import ReleaseRuntime

logger = setup_logger("Main")


async def initialize_dependencies(app: FastAPI) -> None:
    settings = get_settings()
    enabled = init_db()
    if settings.environment == "production" and not enabled:
        raise RuntimeError("Persistent storage is required")
    if enabled:
        await check_db()
        from services.request_store import recover_pending_requests
        await recover_pending_requests()
    if app.state.retrieval_mode == "release":
        owner = create_runtime_initializer(settings)
        app.state.runtime_owner = owner
        runtime = await owner.wait()
        if not isinstance(runtime, ReleaseRuntime) or app.state.startup_status != "initializing":
            raise RuntimeError("Release startup did not produce a usable runtime")
        app.state.runtime = runtime
        app.state.release_id = runtime.release_id
        return
    await asyncio.to_thread(get_sqlite_path)

    # Preserve main's on-demand hydration: probe collection health without
    # loading the corpus into process memory. D4 replaces this legacy adapter.
    client = AsyncQdrantClient(
        url=settings.qdrant_url, api_key=settings.qdrant_api_key or None,
        timeout=10, check_compatibility=False,
    )
    try:
        collection = f"vn_finance_{settings.chunk_strategy}"
        info = await client.get_collection(collection)
        if type(info.points_count) is not int or info.points_count < 1 or info.status != "green":
            raise RuntimeError("Retrieval collection is unavailable")
    finally:
        await client.close()
    retrieval_service.init_retrieval()


async def close_retrieval() -> None:
    await asyncio.to_thread(retrieval_service.close_retrieval)


async def close_runtime(app: FastAPI) -> None:
    app.state.runtime = None
    owner = app.state.runtime_owner
    if owner is not None:
        await owner.aclose()


async def _startup(app: FastAPI) -> None:
    try:
        async with asyncio.timeout(get_settings().startup_timeout_seconds):
            await initialize_dependencies(app)
        if app.state.startup_status != "initializing":
            return
        app.state.ready = True
        app.state.startup_status = "ready"
        logger.info("Dependency initialization succeeded")
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        app.state.ready = False
        app.state.startup_status = "failed"
        app.state.startup_error = "INITIALIZATION_FAILED"
        logger.error("Dependency initialization failed error_type=%s", type(exc).__name__)
        if app.state.retrieval_mode == "release":
            try:
                await close_runtime(app)
            except Exception as cleanup_exc:
                logger.error("Release cleanup failed error_type=%s", type(cleanup_exc).__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.ready = False
    app.state.startup_status = "initializing"
    app.state.startup_error = None
    app.state.startup_task = asyncio.create_task(_startup(app), name="dependency-startup")
    try:
        yield
    finally:
        app.state.ready = False
        app.state.startup_status = "stopping"
        task = app.state.startup_task
        if not task.done():
            task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        pending = getattr(app.state, "cleanup_tasks", set())
        while pending:
            # Cancelling a drain wrapper cannot stop its synchronous SDK worker.
            # Keep the clients alive until the retained work actually finishes.
            batch = tuple(pending)
            await asyncio.gather(*batch, return_exceptions=True)
            # A cancelled drain may register a replacement in its done callback.
            pending.difference_update(batch)
        try:
            if app.state.retrieval_mode == "release":
                await close_runtime(app)
            else:
                await close_retrieval()
        finally:
            await dispose_db()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Vietnamese Financial News RAG API",
        description="Release-bound financial news retrieval with streamed answers.",
        version="1.0.0", lifespan=lifespan,
    )
    settings = get_settings()
    app.state.retrieval_mode = "release" if settings.release_deployment_path is not None else "legacy"
    app.state.runtime = None
    app.state.runtime_owner = None
    app.state.admission = AdmissionController(
        max_concurrent=settings.max_concurrent_inferences,
        guest_limit=settings.guest_requests_per_minute, ip_limit=settings.ip_requests_per_minute,
    )
    app.state.cleanup_tasks = set()
    app.state.ready = False
    app.state.startup_status = "initializing"
    app.state.startup_error = None
    app.add_middleware(BodyLimitMiddleware)
    app.add_middleware(
        CORSMiddleware, allow_origins=get_settings().cors_origins,
        allow_credentials=True, allow_methods=["GET", "HEAD", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )
    app.include_router(identity_router, prefix="/api")
    app.include_router(ask_router)
    app.include_router(feedback_router, prefix="/api")
    app.include_router(sessions_router, prefix="/api")
    app.include_router(admin_router, prefix="/api")
    Instrumentator().instrument(app).expose(
        app, endpoint="/metrics", dependencies=[Depends(require_admin)],
    )

    @app.api_route("/", methods=["GET", "HEAD"])
    @app.api_route("/livez", methods=["GET", "HEAD"])
    async def liveness():
        return {"status": "ok", "service": "rag-vn-finance-backend"}

    @app.api_route("/api/health", methods=["GET", "HEAD"])
    @app.api_route("/readyz", methods=["GET", "HEAD"])
    async def readiness(request: Request):
        ready = request.app.state.ready
        status = "ready" if ready else request.app.state.startup_status
        return JSONResponse(
            {"status": status}, status_code=200 if ready else 503,
            headers={"Cache-Control": "no-store"},
        )
    return app


app = create_app()
