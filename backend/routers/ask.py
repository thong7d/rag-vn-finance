"""
ask.py — FastAPI router for POST /api/ask and GET /api/health.

Pipeline (async orchestration with SSE progress events):
  1. [If decompose] event: decomposition {sub_queries: [...]}
  2. event: progress  {step: "embedding",     label: ..., eta_s: 2}
  3. bounded query execution — dense and sparse ranked lists stay independent
  4. event: progress  {step: "sparse_search", label: ..., eta_s: 1}
  5. report retrieval completion; individual modality errors may degrade safely
  6. event: progress  {step: "rerank",        label: ..., eta_s: 3}
  7. fuse_and_rerank() — RRF + Cohere Rerank
  8. stream_answer()  — sources → token × N → done

On any step failure:
  event: error {code: str, message: str}; upstream details remain private.
"""

import asyncio
import json
import time
import uuid
from contextlib import aclosing

from typing import Annotated
import anyio
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import StringConstraints
from core.security import get_guest_id
from core.readiness import require_ready
from core.streaming import OwnedStreamingResponse
from core.workers import WorkTracker
from rag_release.retrieval import collect_rank_lists
from pydantic import BaseModel

from core.config import get_settings
from core.logging import bind_log_context, setup_logger
from core.metrics import (
    rag_degraded_total,
    rag_request_duration_seconds,
    rag_requests_total,
    rag_ttft_seconds,
)
from core.tracing import new_trace_id, start_span
from services import retrieval as retrieval_service
from services.decomposer import decompose_query
from services.generation import stream_answer
from services.audit_logger import authorize_session
from services.request_store import begin_request, complete_request, fail_request
from services.release_runtime import ReleaseRuntime

logger = setup_logger("AskRouter")
router = APIRouter()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# ── Main Pipeline Generator ───────────────────────────────────────────────────

async def _pipeline_events(
    question: str,
    decompose: bool,
    session_id: str,
    user_id: str,
    message_id: str,
    tracker: WorkTracker, runtime: ReleaseRuntime | None = None,
):
    """
    Full async RAG pipeline as an SSE generator.

    Event sequence:
      [decomposition] → progress (embedding) → progress (sparse_search) → progress (rerank)
      → sources → token × N → done (includes message_id)
      → error (on failure)
    """
    # ── Step 0 (optional): Query Decomposition ─────────────────────────────
    queries = [question]  # default: single query
    if decompose:
        yield _sse("progress", {
            "step": "decompose",
            "label": "Đang phân tích câu hỏi phức hợp...",
            "eta_s": 3,
        })
        try:
            sub_queries = await tracker.call(runtime.decompose_query if runtime else decompose_query, question)
            queries = sub_queries
            yield _sse("decomposition", {
                "original": question,
                "sub_queries": sub_queries,
            })
        except Exception as e:
            logger.warning("Decomposition failed error_type=%s", type(e).__name__)
            queries = [question]

    # ── Step 1: Dense retrieval (includes HF embedding + Qdrant search) ──────
    yield _sse("progress", {
        "step": "embedding",
        "label": f"Đang vector hóa {'câu hỏi' if len(queries) == 1 else f'{len(queries)} sub-queries'}...",
        "eta_s": 2 * len(queries),
    })

    if runtime is not None:
        with start_span("retrieval", release_id=runtime.release_id):
            result = await runtime.retrieve(question, queries, run_sync=tracker.call)
        if result.degraded:
            for mod in result.degraded:
                rag_degraded_total.labels(modality=mod).inc()
            logger.warning("Retrieval degraded modalities=%s", ",".join(result.degraded))
        if not result.sources:
            yield _sse("error", {"code": "RETRIEVAL_UNAVAILABLE", "message": "Retrieval is unavailable."})
            return
        with start_span("generation", release_id=runtime.release_id):
            async with aclosing(runtime.stream_answer(question, result.sources, message_id=message_id)) as stream:
                async for chunk in stream:
                    yield chunk
        return

    settings = get_settings()
    with start_span("retrieval.collect"):
        batch = await collect_rank_lists(
            queries, dense=retrieval_service.dense_retrieve, sparse=retrieval_service.sparse_retrieve,
            candidates=settings.top_k_hybrid, max_subqueries=settings.decompose_max_subqueries,
            parallel_queries=settings.retrieval_parallel_queries, run_sync=tracker.call,
        )
    if batch.degraded:
        for mod in batch.degraded:
            rag_degraded_total.labels(modality=mod).inc()
        logger.warning("Retrieval degraded modalities=%s", ",".join(batch.degraded))
    if not any(batch.rank_lists):
        yield _sse("error", {"code": "RETRIEVAL_UNAVAILABLE", "message": "Retrieval is unavailable."})
        return

    yield _sse("progress", {
        "step": "sparse_search",
        "label": "Đã tìm các nguồn liên quan.",
        "eta_s": 1,
    })
    yield _sse("progress", {
        "step": "rerank",
        "label": "Đang chọn các nguồn phù hợp nhất...",
        "eta_s": 3,
    })
    try:
        sources = await tracker.call(
            retrieval_service.fuse_and_rerank, question, batch.rank_lists,
        )
        if not sources:
            raise ValueError("No retrievable source metadata")
    except Exception as exc:
        logger.error("Rerank failed error_type=%s", type(exc).__name__)
        yield _sse("error", {"code": "RETRIEVAL_UNAVAILABLE", "message": "Retrieval is unavailable."})
        return

    # ── Step 4: LLM Generation (async SSE stream) ─────────────────────────────
    async with aclosing(stream_answer(question, sources, message_id=message_id)) as stream:
        async for chunk in stream:
            yield chunk



async def _record_failure(message_id: str, status: str, code: str, started: float) -> None:
    # Starlette disconnects cancel an AnyIO scope; shield only bounded DB cleanup.
    with anyio.CancelScope(shield=True):
        with anyio.move_on_after(5):
            try:
                await fail_request(
                    message_id=message_id, status=status, error_code=code,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                )
            except Exception as exc:
                logger.error("Request state write failed error_type=%s", type(exc).__name__)


async def _run_pipeline(
    question: str, decompose: bool, session_id: str, user_id: str, message_id: str,
    request_id: str | None = None, release_id: str | None = None, tracker: WorkTracker | None = None,
    runtime: ReleaseRuntime | None = None, trace_id: str | None = None,
):
    tracker = tracker or WorkTracker()
    started = time.perf_counter()
    trace_id = trace_id or new_trace_id()
    sources, sub_queries = [], None
    events = _pipeline_events(question, decompose, session_id, user_id, message_id, tracker, runtime)
    terminal = False
    first_token_seen = False
    with bind_log_context(request_id=request_id, trace_id=trace_id, release_id=release_id):
        try:
            async with asyncio.timeout(get_settings().request_deadline_seconds):
                yield _sse("meta", {
                    "request_id": request_id, "trace_id": trace_id, "message_id": message_id,
                    "session_id": session_id, "release_id": release_id,
                })
                async for frame in events:
                    kind = frame.split("\n", 1)[0].removeprefix("event: ")
                    payload = json.loads(next(line[6:] for line in frame.splitlines() if line.startswith("data: ")))
                    if kind == "sources":
                        sources = payload["sources"]
                    elif kind == "decomposition":
                        sub_queries = payload["sub_queries"]
                    elif kind == "token" and not first_token_seen:
                        first_token_seen = True
                        rag_ttft_seconds.labels(model=payload.get("model") or "unknown").observe(
                            time.perf_counter() - started
                        )
                    elif kind == "done":
                        elapsed = time.perf_counter() - started
                        await complete_request(
                            message_id=message_id, answer=payload["full_answer"],
                            model=payload.get("model"), latency_ms=int(elapsed * 1000),
                            sources=sources, sub_queries=sub_queries,
                        )
                        terminal = True
                        rag_requests_total.labels(outcome="succeeded", degraded="false").inc()
                        rag_request_duration_seconds.labels(outcome="succeeded").observe(elapsed)
                        yield _sse("done", {
                            **payload, "message_id": message_id,
                            "request_id": request_id, "trace_id": trace_id, "release_id": release_id,
                        })
                        return
                    elif kind == "error":
                        elapsed = time.perf_counter() - started
                        code = payload.get("code", "PIPELINE_UNAVAILABLE")
                        await fail_request(
                            message_id=message_id, error_code=code,
                            latency_ms=int(elapsed * 1000),
                        )
                        terminal = True
                        rag_requests_total.labels(outcome="failed", degraded="false").inc()
                        rag_request_duration_seconds.labels(outcome="failed").observe(elapsed)
                        yield _sse("error", {"code": code, "message": "The answer could not be completed."})
                        return
                    yield frame
                raise RuntimeError("Pipeline ended without a terminal event")
        except (asyncio.CancelledError, GeneratorExit):
            if not terminal:
                elapsed = time.perf_counter() - started
                rag_requests_total.labels(outcome="cancelled", degraded="false").inc()
                rag_request_duration_seconds.labels(outcome="cancelled").observe(elapsed)
                await _record_failure(message_id, "cancelled", "CLIENT_DISCONNECTED", started)
            raise
        except TimeoutError:
            elapsed = time.perf_counter() - started
            rag_requests_total.labels(outcome="failed", degraded="false").inc()
            rag_request_duration_seconds.labels(outcome="failed").observe(elapsed)
            await _record_failure(message_id, "failed", "DEADLINE_EXCEEDED", started)
            yield _sse("error", {"code": "DEADLINE_EXCEEDED", "message": "The request timed out."})
        except Exception as exc:
            elapsed = time.perf_counter() - started
            code = "STORAGE_UNAVAILABLE" if isinstance(exc, HTTPException) and exc.status_code == 503 else "PIPELINE_UNAVAILABLE"
            logger.error("Request failed error_type=%s", type(exc).__name__)
            rag_requests_total.labels(outcome="failed", degraded="false").inc()
            rag_request_duration_seconds.labels(outcome="failed").observe(elapsed)
            await _record_failure(message_id, "failed", code, started)
            yield _sse("error", {"code": code, "message": "The answer could not be saved or completed."})
        finally:
            # Closing a suspended provider iterator must run its network cleanup.
            with anyio.CancelScope(shield=True):
                with anyio.move_on_after(5):
                    await events.aclose()


# ── Routes ────────────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
    decompose: bool = False
    session_id: uuid.UUID | None = None


@router.post("/api/ask")
async def ask(request: AskRequest, http_request: Request, guest_id: Annotated[str, Depends(get_guest_id)],
              _ready: Annotated[None, Depends(require_ready)]):
    """
    Main RAG endpoint — streams SSE events.

    Full event sequence:
      [decomposition: {sub_queries}]        — only if decompose=true
      progress: {step, label, eta_s}   × 3  (embedding, sparse_search, rerank)
      sources:  {sources: [...]}
      token:    {token: str, model: str}  × N
      done:     {full_answer: str, model: str, message_id: str}
      error:    {code: str, message: str}   — on any failure
    """
    question = request.question.strip()
    # Generate session and user IDs if not provided by frontend
    session_id = str(request.session_id or uuid.uuid4())
    user_id = guest_id
    message_id = str(uuid.uuid4())  # unique ID for this Q&A pair

    request_id = str(uuid.uuid4())
    # Capture once before the first admission/persistence await. All subsequent
    # operations retain this value even if the application pointer changes.
    runtime = getattr(http_request.app.state, "runtime", None)
    if ((runtime is not None and not isinstance(runtime, ReleaseRuntime))
            or (runtime is None and getattr(http_request.app.state, "retrieval_mode", "legacy") == "release")):
        raise HTTPException(503, detail={"code": "RELEASE_UNAVAILABLE", "message": "The release is unavailable."})
    release_id = runtime.release_id if runtime else getattr(http_request.app.state, "release_id", None)
    reservation = runtime.token_reservation(decompose=request.decompose) if runtime else None
    client_ip = http_request.client.host if http_request.client else "unknown"
    lease = await http_request.app.state.admission.acquire(user_id, client_ip)
    try:
        async with asyncio.timeout(5):
            await authorize_session(session_id=session_id, user_id=user_id)
            await begin_request(
                session_id=session_id, user_id=user_id, message_id=message_id,
                request_id=request_id, question=question, decompose=request.decompose,
                release_id=release_id,
                token_reservation=reservation,
            )
    except TimeoutError:
        await lease.release()
        raise HTTPException(503, detail={"code": "STORAGE_UNAVAILABLE", "message": "Storage admission timed out."}) from None
    except BaseException:
        await lease.release()
        raise
    logger.info("Request received request_id=%s message_id=%s", request_id, message_id)

    started = time.perf_counter()
    tracker = WorkTracker()

    async def finalize():
        try:
            await _record_failure(message_id, "cancelled", "CLIENT_DISCONNECTED", started)
        finally:
            if tracker.pending:
                async def drain():
                    try:
                        await tracker.wait()
                    finally:
                        await lease.release()
                pending = http_request.app.state.cleanup_tasks
                def completed(task):
                    pending.discard(task)
                    if task.cancelled():
                        # Cancellation before the first step skips even finally.
                        # A replacement retains both tracker and idempotent lease.
                        retain()
                    elif task.exception() is not None:
                        logger.error("Request drain failed error_type=%s", type(task.exception()).__name__)
                def retain():
                    task = asyncio.create_task(drain(), name="drain-" + request_id)
                    pending.add(task)
                    task.add_done_callback(completed)
                retain()
            else:
                await lease.release()

    return OwnedStreamingResponse(
        _run_pipeline(
            question,
            decompose=request.decompose,
            session_id=session_id,
            user_id=user_id,
            message_id=message_id, request_id=request_id, release_id=release_id, tracker=tracker,
            runtime=runtime,
        ),
        finalize=finalize,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # disable Nginx buffering on Render
        },
    )
