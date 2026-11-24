"""Bootstrap a signed, same-origin guest identity without requiring login."""
import uuid

from fastapi import APIRouter, Request, Response

from core.config import get_settings
from core.security import COOKIE_NAME, _serializer, read_guest, verify_origin

router = APIRouter()


@router.post("/identity")
async def bootstrap_identity(request: Request, response: Response):
    verify_origin(request)
    guest = read_guest(request)
    created = guest is None
    if created:
        guest_id = str(uuid.uuid4())
        guest = f"guest:{guest_id}"
        response.set_cookie(
            COOKIE_NAME,
            _serializer().dumps({"v": 1, "guest_id": guest_id}),
            max_age=get_settings().session_ttl_seconds,
            httponly=True,
            secure=get_settings().environment == "production",
            samesite="lax",
            path="/",
        )
    response.headers["Cache-Control"] = "no-store"
    return {"user_id": guest, "new_identity": created}
