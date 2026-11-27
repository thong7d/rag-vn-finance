"""logging.py — Structured JSON logging with trace correlation and secret redaction."""

import contextvars
import json
import logging
import re
import sys
from contextlib import contextmanager
from datetime import datetime, timezone

_LOG_CONTEXT: contextvars.ContextVar[dict[str, str]] = contextvars.ContextVar("rag_log_context", default={})

_SECRET_PATTERNS = (
    re.compile(r"(postgres(?:ql)?://[^\s:@]+:)[^\s@]+(@)"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE),
    re.compile(r"\b(sk-[A-Za-z0-9_\-]{12,}|AIza[A-Za-z0-9_\-]{16,}|ghp_[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{16,}|gsk_[A-Za-z0-9]{16,})\b"),
)


def redact_secrets(text: str) -> str:
    """Mask credential tokens and DB passwords before emitting logs."""
    result = text
    result = _SECRET_PATTERNS[0].sub(r"\1***\2", result)
    result = _SECRET_PATTERNS[1].sub(r"\1***", result)
    result = _SECRET_PATTERNS[2].sub("***", result)
    return result


@contextmanager
def bind_log_context(**fields: str | None):
    """Bind correlation fields (request_id, trace_id, span_id, release_id) to the current async context."""
    previous = _LOG_CONTEXT.get()
    current = dict(previous)
    for key, value in fields.items():
        if value is not None:
            current[key] = str(value)
    token = _LOG_CONTEXT.set(current)
    try:
        yield
    finally:
        try:
            _LOG_CONTEXT.reset(token)
        except ValueError:
            # Async generator aclose() on client disconnect can run in a different ContextVar context.
            _LOG_CONTEXT.set(previous)


class JsonLogFormatter(logging.Formatter):
    """Format log records as single-line JSON with correlation context and secret redaction."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        ctx = _LOG_CONTEXT.get()
        if ctx:
            payload.update(ctx)
        if record.exc_info and record.exc_info[0] is not None:
            payload["exception_type"] = record.exc_info[0].__name__
        return json.dumps(payload, ensure_ascii=False)


def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonLogFormatter())
    logger.addHandler(handler)
    logger.propagate = False
    return logger
