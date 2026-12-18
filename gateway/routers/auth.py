"""Authenticated access endpoint: model alias catalog for callers."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, Request

from ..deps import llm_identity
from ..models import LLMModelList, LLMModelObject

models_router = APIRouter(tags=["llm-gateway"])


@models_router.get("/v1/models", response_model=LLMModelList)
async def llm_models(request: Request, _: str = Depends(llm_identity)) -> LLMModelList:
    now = int(time.time())
    aliases = sorted(request.app.state.config.llm_gateway.models)
    return LLMModelList(data=[LLMModelObject(id=alias, created=now) for alias in aliases])
