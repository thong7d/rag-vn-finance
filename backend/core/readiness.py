"""Serving readiness is separate from process liveness."""
from fastapi import HTTPException, Request


def require_ready(request: Request) -> None:
    if not getattr(request.app.state, "ready", False):
        raise HTTPException(
            503,
            detail={"code": "NOT_READY", "message": "The service is initializing or unavailable."},
            headers={"Retry-After": "5"},
        )
