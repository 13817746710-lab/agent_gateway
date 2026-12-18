"""Observability/admin endpoints: usage ledger queries and routing status."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query, Request

from ..deps import llm_identity

admin_router = APIRouter(tags=["llm-gateway-admin"])


@admin_router.get("/admin/usage")
async def llm_admin_usage(
    request: Request,
    limit: int = Query(default=100, ge=1, le=1000),
    _: str = Depends(llm_identity),
) -> dict[str, Any]:
    return {"data": await request.app.state.llm_usage.recent(limit)}


@admin_router.get("/admin/routes")
async def llm_admin_routes(request: Request, _: str = Depends(llm_identity)) -> dict[str, Any]:
    settings = request.app.state.config.llm_gateway
    return {
        "models": {alias: model.to_dict() for alias, model in settings.models.items()},
        "circuits": request.app.state.llm_model_router.status(),
        "concurrency": {"max_per_provider": settings.concurrency.max_per_provider},
        "budget": {
            "enabled": settings.budget.enabled,
            "window_seconds": settings.budget.window_seconds,
            "max_cost_usd": settings.budget.max_cost_usd,
            "max_total_tokens": settings.budget.max_total_tokens,
        },
    }
