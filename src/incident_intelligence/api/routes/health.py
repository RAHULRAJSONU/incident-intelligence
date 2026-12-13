from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from incident_intelligence.config import get_settings
from incident_intelligence.observability.database import check_database

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
async def liveness() -> dict[str, str]:
    # Liveness should not depend on PostgreSQL: restart only if process is dead.
    return {"status": "alive"}


@router.get("/ready")
async def readiness(request: Request) -> JSONResponse:
    if not getattr(request.app.state, "resources_initialized", False):
        return JSONResponse(status_code=503, content={"status": "not_ready"})
    try:
        settings = get_settings()
        await check_database(settings.database_url.get_secret_value())
    except Exception:
        # Avoid returning credentials, driver errors, or internal details publicly.
        return JSONResponse(status_code=503, content={"status": "not_ready", "dependency": "postgres"})
    return JSONResponse(status_code=200, content={"status": "ready"})
