"""Administrative aggregates require a server-side credential."""
from fastapi import APIRouter, Depends

from core.security import require_admin
from services.audit_logger import get_admin_metrics

router = APIRouter(dependencies=[Depends(require_admin)])


@router.get("/admin/metrics")
async def fetch_admin_metrics():
    return await get_admin_metrics()
