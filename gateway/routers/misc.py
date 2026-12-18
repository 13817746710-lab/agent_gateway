"""Health/readiness probes and stream checkpoint recovery endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from ..deps import llm_identity
from ..utils import LLMGatewayError

health_router = APIRouter(tags=["health"])
streams_router = APIRouter(tags=["llm-gateway"])


@health_router.get("/healthz", include_in_schema=False)
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@health_router.get("/readyz", include_in_schema=False)
async def readyz(request: Request):
    try:
        await request.app.state.db.ping()
    except Exception:
        return JSONResponse(status_code=503, content={"status": "not_ready"})
    return {"status": "ready", "service": request.app.state.config.llm_gateway.service_name}


@streams_router.get("/v1/streams/{request_id}/checkpoint")
async def llm_stream_checkpoint(
    request_id: str,
    request: Request,
    _: str = Depends(llm_identity),
) -> dict[str, Any]:
    checkpoint = await request.app.state.llm_usage.get_checkpoint(request_id)
    if checkpoint is None:
        raise LLMGatewayError(
            f"Stream checkpoint {request_id!r} was not found",
            status_code=404,
            error_type="invalid_request_error",
            code="checkpoint_not_found",
        )
    return checkpoint
