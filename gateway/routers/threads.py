"""Prompt template governance endpoints: publish versions, inspect and render."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request

from ..deps import llm_identity
from ..models import LLMPromptCreate, LLMPromptRecord, LLMPromptRender

prompts_router = APIRouter(tags=["llm-gateway"])


@prompts_router.post("/v1/prompts", response_model=LLMPromptRecord, status_code=201)
async def create_llm_prompt(
    payload: LLMPromptCreate,
    request: Request,
    _: str = Depends(llm_identity),
) -> LLMPromptRecord:
    return await request.app.state.llm_prompts.create_version(payload)


@prompts_router.get("/v1/prompts", response_model=list[LLMPromptRecord])
async def list_llm_prompts(
    request: Request,
    _: str = Depends(llm_identity),
) -> list[LLMPromptRecord]:
    return await request.app.state.llm_prompts.list()


@prompts_router.get("/v1/prompts/{prompt_id}", response_model=LLMPromptRecord)
async def get_llm_prompt(
    prompt_id: str,
    request: Request,
    version: int | None = None,
    _: str = Depends(llm_identity),
) -> LLMPromptRecord:
    return await request.app.state.llm_prompts.get(prompt_id, version)


@prompts_router.post("/v1/prompts/{prompt_id}/render")
async def render_llm_prompt(
    prompt_id: str,
    payload: LLMPromptRender,
    request: Request,
    _: str = Depends(llm_identity),
) -> dict[str, Any]:
    prompt, content = await request.app.state.llm_prompts.render(prompt_id, payload.variables, payload.version)
    return {"id": prompt.id, "version": prompt.version, "role": prompt.role, "content": content}
