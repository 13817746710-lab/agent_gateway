"""Model invocation endpoints: unified protocol entry for chat and responses."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..deps import llm_identity
from ..models import LLMChatCompletionRequest, LLMResponsesRequest

invoke_router = APIRouter(tags=["llm-gateway"])


def _stream_headers(request_id: str) -> dict[str, str]:
    return {
        "X-Request-ID": request_id,
        "Cache-Control": "no-cache, no-transform",
        "X-Accel-Buffering": "no",
    }


@invoke_router.post("/v1/chat/completions")
async def llm_chat_completions(
    payload: LLMChatCompletionRequest,
    request: Request,
    identity: str = Depends(llm_identity),
):
    gateway = request.app.state.llm_gateway
    body, prompt_meta = await gateway.prepare_body(
        "chat", payload.model_dump(exclude_none=True), payload.gateway_prompt
    )
    if payload.stream:
        iterator, request_id = await gateway.stream("chat", body, identity, prompt_meta, request)
        return StreamingResponse(
            iterator,
            media_type="text/event-stream",
            headers=_stream_headers(request_id),
        )
    result, request_id = await gateway.call_json("chat", body, identity, prompt_meta)
    return JSONResponse(result, headers={"X-Request-ID": request_id})


@invoke_router.post("/v1/responses")
async def llm_responses(
    payload: LLMResponsesRequest,
    request: Request,
    identity: str = Depends(llm_identity),
):
    gateway = request.app.state.llm_gateway
    body, prompt_meta = await gateway.prepare_body(
        "responses", payload.model_dump(exclude_none=True), payload.gateway_prompt
    )
    if payload.stream:
        iterator, request_id = await gateway.stream("responses", body, identity, prompt_meta, request)
        return StreamingResponse(
            iterator,
            media_type="text/event-stream",
            headers=_stream_headers(request_id),
        )
    result, request_id = await gateway.call_json("responses", body, identity, prompt_meta)
    return JSONResponse(result, headers={"X-Request-ID": request_id})
