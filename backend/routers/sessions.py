"""History is always scoped to the authenticated guest, never a client UUID."""
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query

from core.security import get_guest_id
from services.audit_logger import get_user_sessions, get_session_messages

router = APIRouter()


@router.get("/sessions")
async def list_user_sessions(
    guest_id: Annotated[str, Depends(get_guest_id)],
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0, le=10000),
):
    return {"sessions": await get_user_sessions(user_id=guest_id, limit=limit, offset=offset)}


@router.get("/sessions/{session_id}/messages")
async def list_session_messages(
    session_id: uuid.UUID,
    guest_id: Annotated[str, Depends(get_guest_id)],
    limit: int = Query(100, ge=1, le=100),
    offset: int = Query(0, ge=0, le=10000),
):
    return {"messages": await get_session_messages(session_id=str(session_id), user_id=guest_id,
                                                    limit=limit, offset=offset)}
