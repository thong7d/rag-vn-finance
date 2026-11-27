"""tracing.py — Lightweight W3C trace/span correlation for RAG pipeline stages."""

import time
import uuid
from contextlib import contextmanager

from core.logging import bind_log_context, setup_logger

logger = setup_logger("Tracing")


def new_trace_id() -> str:
    return uuid.uuid4().hex


def new_span_id() -> str:
    return uuid.uuid4().hex[:16]


@contextmanager
def start_span(name: str, **attributes: str | int | float | bool | None):
    """Create a correlated span around a pipeline stage and record duration/outcome."""
    span_id = new_span_id()
    started = time.perf_counter()
    status = "ok"
    with bind_log_context(span_id=span_id, span_name=name):
        try:
            yield span_id
        except BaseException as exc:
            status = type(exc).__name__
            raise
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            safe_attrs = " ".join(
                f"{k}={v}" for k, v in attributes.items() if v is not None
            )
            logger.info("span=%s status=%s duration_ms=%.2f %s", name, status, duration_ms, safe_attrs)
