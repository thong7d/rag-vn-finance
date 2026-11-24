"""Server-issued guest capabilities and a separate administrative credential."""
import secrets
import uuid
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from itsdangerous import BadData, URLSafeTimedSerializer

from core.config import get_settings

COOKIE_NAME = "rag_guest"
_DEV_SECRET = secrets.token_urlsafe(48)
_bearer = HTTPBearer(auto_error=False)


def _serializer() -> URLSafeTimedSerializer:
    settings = get_settings()
    return URLSafeTimedSerializer(settings.session_secret or _DEV_SECRET, salt="rag-guest-v1")


def read_guest(request: Request) -> str | None:
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        return None
    try:
        claims = _serializer().loads(token, max_age=get_settings().session_ttl_seconds)
        if not isinstance(claims, dict) or claims.get("v") != 1:
            return None
        return f"guest:{uuid.UUID(claims['guest_id'])}"
    except (BadData, ValueError, TypeError, KeyError, AttributeError):
        return None


def verify_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if origin is not None and origin not in get_settings().cors_origins:
        raise HTTPException(403, detail={"code": "ORIGIN_DENIED", "message": "Origin is not allowed."})


async def get_guest_id(request: Request) -> str:
    if request.method not in {"GET", "HEAD", "OPTIONS"}:
        verify_origin(request)
    guest = read_guest(request)
    if guest is None:
        raise HTTPException(401, detail={"code": "GUEST_REQUIRED", "message": "Initialize a guest session first."})
    return guest


async def require_admin(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> None:
    key = get_settings().admin_api_key
    if not key:
        raise HTTPException(503, detail={"code": "ADMIN_DISABLED", "message": "Administrative access is disabled."})
    if credentials is None or not secrets.compare_digest(credentials.credentials, key):
        raise HTTPException(401, detail={"code": "ADMIN_REQUIRED", "message": "Administrative credential required."},
                            headers={"WWW-Authenticate": "Bearer"})
