"""Validated feedback scoped to the signed guest identity."""
import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from core.security import get_guest_id
from services.audit_logger import save_feedback

router = APIRouter()


class FeedbackRequest(BaseModel):
    message_id: uuid.UUID
    vote: Literal["up", "down"]
    comment: str | None = Field(None, max_length=2000)


@router.post("/feedback")
async def submit_user_feedback(req: FeedbackRequest, guest_id: Annotated[str, Depends(get_guest_id)]):
    return await save_feedback(
        message_id=str(req.message_id), user_id=guest_id, vote=req.vote, comment=req.comment,
    )
