from fastapi import APIRouter, Response, status
from sqlalchemy import text

from app.api.deps import CacheDep, SessionDep

router = APIRouter(tags=["health"])


@router.get("/health")
async def liveness() -> dict:
    return {"status": "ok"}


@router.get("/health/ready")
async def readiness(session: SessionDep, cache: CacheDep, response: Response) -> dict:
    checks: dict[str, str] = {}
    try:
        await session.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as exc:  # report, don't crash the probe
        checks["database"] = f"error: {type(exc).__name__}"
    if cache.redis is None:
        checks["cache"] = "disabled"
    else:
        checks["cache"] = "ok" if await cache.ping() else "unavailable"

    # Cache is optional: only the database decides readiness.
    ready = checks["database"] == "ok"
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"status": "ok" if ready else "unavailable", "checks": checks}
