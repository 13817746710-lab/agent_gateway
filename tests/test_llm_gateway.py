"""Tests for the OpenAI-compatible LLM Gateway layer (nine responsibilities).

Covers unified protocol entry, credential isolation/rate limiting, model alias
routing, retry/fallback/circuit breaker, SSE streaming/checkpoint, structured
output repair, prompt templates, usage/cost ledger, unified error semantics,
plus the optional governance extensions: per-provider concurrency limits and
sliding-window usage budgets.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import httpx
import pytest

from gateway.config import (
    LLMBudgetSettings,
    LLMCircuitBreakerSettings,
    LLMConcurrencySettings,
    LLMGatewaySettings,
    LLMModelRouteSettings,
    LLMPricingSettings,
    LLMProviderSettings,
    LLMRateLimitSettings,
    LLMRetrySettings,
    LLMRouteSettings,
    LLMStreamCheckpointSettings,
)
from gateway.auth import llm_key_fingerprint
from tests.conftest import gateway_client, make_config

GATEWAY_KEY = "gw-test-secret-key"
AUTH_HEADERS = {"Authorization": f"Bearer {GATEWAY_KEY}"}


# ---------------------------------------------------------------------------
# Builders / fixtures
# ---------------------------------------------------------------------------


def provider(name: str = "p1", **overrides: Any) -> LLMProviderSettings:
    defaults: dict[str, Any] = {
        "name": name,
        "base_url": f"http://{name}.test",
        "api_key": "upstream-secret-key",
    }
    defaults.update(overrides)
    return LLMProviderSettings(**defaults)


def route(provider_name: str = "p1", model: str = "real-model", **overrides: Any) -> LLMRouteSettings:
    defaults: dict[str, Any] = {"provider": provider_name, "model": model}
    defaults.update(overrides)
    return LLMRouteSettings(**defaults)


def settings(
    *,
    providers: dict[str, LLMProviderSettings] | None = None,
    models: dict[str, LLMModelRouteSettings] | None = None,
    pricing: dict[str, LLMPricingSettings] | None = None,
    **overrides: Any,
) -> LLMGatewaySettings:
    defaults: dict[str, Any] = {
        "api_keys": [GATEWAY_KEY],
        "structured_output_retries": 1,
        "retry": LLMRetrySettings(max_attempts_per_route=1, base_delay_seconds=0.0, max_delay_seconds=0.0),
        "circuit_breaker": LLMCircuitBreakerSettings(failure_threshold=5, cooldown_seconds=30.0),
        "rate_limit": LLMRateLimitSettings(enabled=False),
        "stream_checkpoint": LLMStreamCheckpointSettings(enabled=False),
    }
    defaults.update(overrides)
    return LLMGatewaySettings(
        providers=providers if providers is not None else {"p1": provider()},
        models=models
        if models is not None
        else {"smart": LLMModelRouteSettings(strategy="priority", routes=[route()])},
        pricing=pricing or {},
        **defaults,
    )


def config_for(tmp_path, llm_settings: LLMGatewaySettings):
    config = make_config(tmp_path / "gateway.db")
    config.llm_gateway = llm_settings
    return config


class Recorder:
    def __init__(self, responder):
        self.calls: list[dict[str, Any]] = []
        self.responder = responder

    def __call__(self, request: httpx.Request) -> httpx.Response:
        raw = request.content.decode("utf-8") if request.content else ""
        try:
            body = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            body = {}
        call = {
            "method": request.method,
            "url": str(request.url),
            "path": request.url.path,
            "authorization": request.headers.get("authorization"),
            "request_id": request.headers.get("x-request-id"),
            "json": body,
        }
        self.calls.append(call)
        return self.responder(request, body, len(self.calls) - 1)


@asynccontextmanager
async def llm_client(config, handler) -> AsyncIterator[httpx.AsyncClient]:
    upstream_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        async with gateway_client(config, llm_http_client=upstream_client) as client:
            yield client
    finally:
        await upstream_client.aclose()


def chat_response(
    content: str = "hello",
    *,
    usage: dict[str, Any] | None = None,
    model: str = "real-model",
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "model": model,
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
            ],
            "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    )


def responses_response(
    text: str = "responses-ok",
    *,
    usage: dict[str, Any] | None = None,
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "resp_1",
            "object": "response",
            "output_text": text,
            "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
            "usage": usage or {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10},
        },
    )


def error_response(status_code: int, message: str = "upstream failed") -> httpx.Response:
    return httpx.Response(status_code, json={"error": {"message": message}})


def sse_chunk(content: str | None = None, *, usage: dict[str, Any] | None = None, finish: str | None = None) -> bytes:
    payload: dict[str, Any] = {
        "id": "chatcmpl-stream",
        "object": "chat.completion.chunk",
        "model": "real-model",
        "choices": [
            {
                "index": 0,
                "delta": {"content": content} if content is not None else {},
                "finish_reason": finish,
            }
        ],
    }
    if usage is not None:
        payload["usage"] = usage
    return f"data: {json.dumps(payload)}\n\n".encode()


class FailingStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]):
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        raise httpx.ReadError("upstream stream broke")

    async def aclose(self) -> None:
        return None


# ---------------------------------------------------------------------------
# 1. Unified protocol entry
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unified_protocol_entry_passthrough_chat_and_responses(tmp_path):
    rec = Recorder(lambda req, body, idx: chat_response() if req.url.path.endswith("/chat/completions") else responses_response())
    cfg = config_for(tmp_path, settings())

    async with llm_client(cfg, rec) as client:
        models = await client.get("/v1/models", headers=AUTH_HEADERS)
        assert models.status_code == 200
        payload = models.json()
        assert payload["object"] == "list"
        assert [m["id"] for m in payload["data"]] == ["smart"]
        assert payload["data"][0]["owned_by"] == "llm-gateway"

        chat = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={
                "model": "smart",
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.2,
                "tools": [{"type": "function", "function": {"name": "search"}}],
                "stream_options": {"include_usage": True},
            },
        )
        assert chat.status_code == 200
        assert chat.json()["choices"][0]["message"]["content"] == "hello"
        assert chat.headers["x-request-id"].startswith("req_")

        first = rec.calls[0]
        assert first["url"] == "http://p1.test/v1/chat/completions"
        assert first["json"]["model"] == "real-model"
        assert first["json"]["tools"] == [{"type": "function", "function": {"name": "search"}}]
        assert first["json"]["stream_options"] == {"include_usage": True}
        assert first["authorization"] == "Bearer upstream-secret-key"

        responses = await client.post(
            "/v1/responses",
            headers=AUTH_HEADERS,
            json={
                "model": "smart",
                "input": "explain",
                "text": {"format": {"type": "text"}},
                "custom_extension": "kept",
            },
        )
        assert responses.status_code == 200
        assert responses.json()["output_text"] == "responses-ok"
        second = rec.calls[1]
        assert second["url"] == "http://p1.test/v1/responses"
        assert second["json"]["input"] == "explain"
        assert second["json"]["custom_extension"] == "kept"
        assert second["json"]["model"] == "real-model"


@pytest.mark.asyncio
async def test_unknown_model_and_protocol_filtering(tmp_path):
    cfg = config_for(
        tmp_path,
        settings(
            providers={"p1": provider()},
            models={
                "chat-only": LLMModelRouteSettings(strategy="priority", routes=[route(api="chat")]),
                "disabled": LLMModelRouteSettings(strategy="priority", routes=[route(provider_name="off")]),
            },
        ),
    )
    rec = Recorder(lambda req, body, idx: chat_response())
    # Rebuild config with an extra disabled provider so alias resolution is testable.
    cfg.llm_gateway.providers["off"] = provider("off", enabled=False)

    async with llm_client(cfg, rec) as client:
        unknown = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"model": "missing", "messages": [{"role": "user", "content": "x"}]},
        )
        assert unknown.status_code == 404
        err = unknown.json()["error"]
        assert err["code"] == "model_not_found" and err["param"] == "model"

        unsupported = await client.post(
            "/v1/responses",
            headers=AUTH_HEADERS,
            json={"model": "chat-only", "input": "x"},
        )
        assert unsupported.status_code == 503
        assert unsupported.json()["error"]["code"] == "no_healthy_route"

        unhealthy = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"model": "disabled", "messages": [{"role": "user", "content": "x"}]},
        )
        assert unhealthy.status_code == 503
        assert unhealthy.json()["error"]["code"] == "no_healthy_route"

        # Stream requests must resolve aliases/routes before returning HTTP 200 SSE.
        stream_missing = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"model": "missing", "messages": [{"role": "user", "content": "x"}], "stream": True},
        )
        assert stream_missing.status_code == 404
        assert stream_missing.json()["error"]["code"] == "model_not_found"
        assert "text/event-stream" not in stream_missing.headers.get("content-type", "")

        stream_unhealthy = await client.post(
            "/v1/responses",
            headers=AUTH_HEADERS,
            json={"model": "chat-only", "input": "x", "stream": True},
        )
        assert stream_unhealthy.status_code == 503
        assert stream_unhealthy.json()["error"]["code"] == "no_healthy_route"

    assert rec.calls == []


# ---------------------------------------------------------------------------
# 2. Credential isolation & rate limiting
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gateway_auth_constant_time_key_isolation_and_usage_fingerprint(tmp_path):
    rec = Recorder(lambda req, body, idx: chat_response())
    cfg = config_for(tmp_path, settings())

    async with llm_client(cfg, rec) as client:
        missing = await client.post(
            "/v1/chat/completions",
            json={"model": "smart", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert missing.status_code == 401
        assert missing.json()["error"] == {
            "message": "Invalid or missing API key",
            "type": "authentication_error",
            "param": None,
            "code": "invalid_api_key",
        }

        wrong = await client.get("/v1/models", headers={"Authorization": "Bearer wrong"})
        assert wrong.status_code == 401
        assert wrong.json()["error"]["code"] == "invalid_api_key"

        x_api_key = await client.get("/v1/models", headers={"X-API-Key": GATEWAY_KEY})
        assert x_api_key.status_code == 200

        ok = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"model": "smart", "messages": [{"role": "user", "content": "TOP-SECRET-PROMPT"}]},
        )
        assert ok.status_code == 200

        assert rec.calls[0]["authorization"] == "Bearer upstream-secret-key"
        assert GATEWAY_KEY not in (rec.calls[0]["authorization"] or "")

        usage = (await client.get("/admin/usage", headers=AUTH_HEADERS)).json()["data"]
        assert len(usage) == 1
        row = usage[0]
        assert row["api_key_hash"] == llm_key_fingerprint(GATEWAY_KEY)
        assert len(row["api_key_hash"]) == 16
        assert row["api_key_hash"] != GATEWAY_KEY
        serialized = json.dumps(row)
        assert GATEWAY_KEY not in serialized
        assert "upstream-secret-key" not in serialized
        assert "TOP-SECRET-PROMPT" not in serialized


@pytest.mark.asyncio
async def test_rate_limit_returns_429_with_retry_after(tmp_path):
    rec = Recorder(lambda req, body, idx: chat_response())
    cfg = config_for(
        tmp_path,
        settings(rate_limit=LLMRateLimitSettings(enabled=True, requests_per_minute=60, burst=1)),
    )

    async with llm_client(cfg, rec) as client:
        first = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"model": "smart", "messages": [{"role": "user", "content": "one"}]},
        )
        assert first.status_code == 200

        second = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"model": "smart", "messages": [{"role": "user", "content": "two"}]},
        )
        assert second.status_code == 429
        assert second.headers["retry-after"] == "1"
        err = second.json()["error"]
        assert err["type"] == "rate_limit_error"
        assert err["code"] == "rate_limit_exceeded"
        assert len(rec.calls) == 1


# ---------------------------------------------------------------------------
# 3. Model alias routing (priority / weighted round robin / circuit breaker)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_priority_routing_and_fallback_on_upstream_error(tmp_path):
    def responder(req, body, idx):
        if req.url.host.startswith("p1"):
            return error_response(503, "p1 down")
        return chat_response(f"from-{req.url.host}")

    rec = Recorder(responder)
    cfg = config_for(
        tmp_path,
        settings(
            providers={"p1": provider("p1"), "p2": provider("p2", api_key="p2-secret")},
            models={
                "smart": LLMModelRouteSettings(
                    strategy="priority",
                    routes=[route("p1", "m1"), route("p2", "m2")],
                )
            },
        ),
    )

    async with llm_client(cfg, rec) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"model": "smart", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.status_code == 200
        assert response.json()["choices"][0]["message"]["content"] == "from-p2.test"

        usage = (await client.get("/admin/usage", headers=AUTH_HEADERS)).json()["data"][0]
        assert usage["requested_model"] == "smart"
        assert usage["provider"] == "p2"
        assert usage["upstream_model"] == "m2"
        assert usage["fallbacks"] == 1
        assert usage["status"] == "success"

    assert [call["url"].split("/")[2] for call in rec.calls] == ["p1.test", "p2.test"]


@pytest.mark.asyncio
async def test_weighted_round_robin_primary_distribution(tmp_path):
    rec = Recorder(lambda req, body, idx: chat_response(req.url.host))
    cfg = config_for(
        tmp_path,
        settings(
            providers={"p1": provider("p1"), "p2": provider("p2")},
            models={
                "fast": LLMModelRouteSettings(
                    strategy="weighted_round_robin",
                    routes=[route("p1", "m1", weight=3), route("p2", "m2", weight=1)],
                )
            },
        ),
    )

    async with llm_client(cfg, rec) as client:
        for _ in range(4):
            response = await client.post(
                "/v1/chat/completions",
                headers=AUTH_HEADERS,
                json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert response.status_code == 200

    hosts = [call["url"].split("/")[2] for call in rec.calls]
    assert hosts == ["p1.test", "p1.test", "p1.test", "p2.test"]


@pytest.mark.asyncio
async def test_circuit_breaker_opens_and_skips_failed_provider(tmp_path):
    def responder(req, body, idx):
        if req.url.host.startswith("p1"):
            return error_response(503, "p1 down")
        return chat_response("from-p2")

    rec = Recorder(responder)
    cfg = config_for(
        tmp_path,
        settings(
            providers={"p1": provider("p1"), "p2": provider("p2")},
            models={
                "smart": LLMModelRouteSettings(
                    strategy="priority",
                    routes=[route("p1", "m1"), route("p2", "m2")],
                )
            },
            circuit_breaker=LLMCircuitBreakerSettings(failure_threshold=2, cooldown_seconds=60.0),
        ),
    )

    async with llm_client(cfg, rec) as client:
        for _ in range(3):
            response = await client.post(
                "/v1/chat/completions",
                headers=AUTH_HEADERS,
                json={"model": "smart", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert response.status_code == 200

        routes = (await client.get("/admin/routes", headers=AUTH_HEADERS)).json()
        assert routes["circuits"]["p1"]["failures"] == 2
        assert routes["circuits"]["p1"]["open"] is True
        assert "smart" in routes["models"]

    hosts = [call["url"].split("/")[2] for call in rec.calls]
    # First two requests hit p1 then p2; after p1 opens the third request skips p1.
    assert hosts == ["p1.test", "p2.test", "p1.test", "p2.test", "p2.test"]


# ---------------------------------------------------------------------------
# 4. Reliability: retry / no retry on 4xx
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_route_retry_succeeds_and_records_retry_count(tmp_path):
    def responder(req, body, idx):
        if idx == 0:
            return error_response(503, "temporary")
        return chat_response("retried-ok")

    rec = Recorder(responder)
    cfg = config_for(
        tmp_path,
        settings(
            retry=LLMRetrySettings(
                max_attempts_per_route=2,
                base_delay_seconds=0.0,
                max_delay_seconds=0.0,
                retry_statuses={503},
            )
        ),
    )

    async with llm_client(cfg, rec) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"model": "smart", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.status_code == 200
        assert response.json()["choices"][0]["message"]["content"] == "retried-ok"

        usage = (await client.get("/admin/usage", headers=AUTH_HEADERS)).json()["data"][0]
        assert usage["retries"] == 1
        assert usage["fallbacks"] == 0
        assert usage["provider"] == "p1"

    assert len(rec.calls) == 2


@pytest.mark.asyncio
async def test_non_retryable_4xx_is_not_retried(tmp_path):
    rec = Recorder(lambda req, body, idx: error_response(400, "bad request"))
    cfg = config_for(
        tmp_path,
        settings(
            retry=LLMRetrySettings(
                max_attempts_per_route=3,
                base_delay_seconds=0.0,
                max_delay_seconds=0.0,
                retry_statuses={503},
            )
        ),
    )

    async with llm_client(cfg, rec) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"model": "smart", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.status_code == 400
        err = response.json()["error"]
        assert err["type"] == "upstream_error"
        assert "HTTP 400" in err["message"]

        usage = (await client.get("/admin/usage", headers=AUTH_HEADERS)).json()["data"][0]
        assert usage["retries"] == 0
        assert usage["status"] == "error"
        assert usage["status_code"] == 400

    assert len(rec.calls) == 1


# ---------------------------------------------------------------------------
# 5. Streaming, cancellation-safe fallback and checkpoints
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_streaming_forwarding_usage_and_checkpoint(tmp_path):
    chunks = [
        sse_chunk("Hel"),
        sse_chunk("lo"),
        sse_chunk(usage={"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}, finish="stop"),
        b"data: [DONE]\n\n",
    ]
    rec = Recorder(
        lambda req, body, idx: httpx.Response(
            200,
            content=b"".join(chunks),
            headers={"content-type": "text/event-stream"},
        )
    )
    cfg = config_for(
        tmp_path,
        settings(
            stream_checkpoint=LLMStreamCheckpointSettings(
                enabled=True, flush_interval_seconds=0.0, max_chars=1000
            )
        ),
    )

    async with llm_client(cfg, rec) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={
                "model": "smart",
                "messages": [{"role": "user", "content": "stream please"}],
                "stream": True,
            },
        )
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["cache-control"] == "no-cache, no-transform"
        assert response.headers["x-accel-buffering"] == "no"
        request_id = response.headers["x-request-id"]
        assert request_id.startswith("req_")
        text = response.text
        assert '"content": "Hel"' in text
        assert '"content": "lo"' in text
        assert "data: [DONE]" in text
        assert rec.calls[0]["json"]["stream"] is True
        assert rec.calls[0]["json"]["model"] == "real-model"

        usage = (await client.get("/admin/usage", headers=AUTH_HEADERS)).json()["data"][0]
        assert usage["stream"] == 1
        assert usage["status"] == "success"
        assert usage["status_code"] == 200
        assert usage["input_tokens"] == 12
        assert usage["output_tokens"] == 4
        assert usage["first_token_ms"] is not None
        assert usage["latency_ms"] >= 0

        checkpoint = await client.get(f"/v1/streams/{request_id}/checkpoint", headers=AUTH_HEADERS)
        assert checkpoint.status_code == 200
        body = checkpoint.json()
        assert body["status"] == "success"
        assert body["content"] == "Hello"
        assert body["request_id"] == request_id

        missing = await client.get("/v1/streams/req_missing/checkpoint", headers=AUTH_HEADERS)
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "checkpoint_not_found"


@pytest.mark.asyncio
async def test_streaming_falls_back_only_before_first_chunk(tmp_path):
    p2_stream = b"".join([sse_chunk("fallback-ok"), b"data: [DONE]\n\n"])

    def responder(req, body, idx):
        if req.url.host.startswith("p1"):
            return error_response(503, "p1 unavailable")
        return httpx.Response(200, content=p2_stream, headers={"content-type": "text/event-stream"})

    rec = Recorder(responder)
    cfg = config_for(
        tmp_path,
        settings(
            providers={"p1": provider("p1"), "p2": provider("p2")},
            models={
                "smart": LLMModelRouteSettings(
                    strategy="priority", routes=[route("p1", "m1"), route("p2", "m2")]
                )
            },
        ),
    )

    async with llm_client(cfg, rec) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"model": "smart", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
        assert response.status_code == 200
        assert "fallback-ok" in response.text
        assert "data: [DONE]" in response.text

        usage = (await client.get("/admin/usage", headers=AUTH_HEADERS)).json()["data"][0]
        assert usage["provider"] == "p2"
        assert usage["upstream_model"] == "m2"
        assert usage["fallbacks"] == 1
        assert usage["status"] == "success"

    assert [call["url"].split("/")[2] for call in rec.calls] == ["p1.test", "p2.test"]


@pytest.mark.asyncio
async def test_streaming_error_after_first_chunk_does_not_switch_provider(tmp_path):
    first_chunk = sse_chunk("partial")

    def responder(req, body, idx):
        if req.url.host.startswith("p1"):
            return httpx.Response(
                200,
                stream=FailingStream([first_chunk]),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(200, content=b"should-not-be-used", headers={"content-type": "text/event-stream"})

    rec = Recorder(responder)
    cfg = config_for(
        tmp_path,
        settings(
            providers={"p1": provider("p1"), "p2": provider("p2")},
            models={
                "smart": LLMModelRouteSettings(
                    strategy="priority", routes=[route("p1", "m1"), route("p2", "m2")]
                )
            },
            stream_checkpoint=LLMStreamCheckpointSettings(enabled=True, flush_interval_seconds=0.0, max_chars=1000),
        ),
    )

    async with llm_client(cfg, rec) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"model": "smart", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
        assert response.status_code == 200
        text = response.text
        assert "partial" in text
        assert '"error"' in text
        assert "stream interrupted" in text or "stream broke" in text
        assert "data: [DONE]" in text
        assert "should-not-be-used" not in text

        request_id = response.headers["x-request-id"]
        usage = (await client.get("/admin/usage", headers=AUTH_HEADERS)).json()["data"][0]
        assert usage["status"] == "error"
        assert usage["status_code"] == 502
        assert usage["error_type"] == "stream_error"
        assert usage["fallbacks"] == 0

        checkpoint = (await client.get(f"/v1/streams/{request_id}/checkpoint", headers=AUTH_HEADERS)).json()
        assert checkpoint["status"] == "error"
        assert checkpoint["content"] == "partial"

    assert len(rec.calls) == 1


# ---------------------------------------------------------------------------
# 6. Structured output governance
# ---------------------------------------------------------------------------


PERSON_SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string", "minLength": 1}, "age": {"type": "integer", "minimum": 0}},
    "required": ["name", "age"],
    "additionalProperties": False,
}


@pytest.mark.asyncio
async def test_structured_output_repairs_invalid_json_once(tmp_path):
    def responder(req, body, idx):
        if idx == 0:
            # Fenced JSON missing the required "age" field.
            return chat_response('```json\n{"name": "Ada"}\n```')
        return chat_response('{"name": "Ada", "age": 36}')

    rec = Recorder(responder)
    cfg = config_for(tmp_path, settings(structured_output_retries=1))

    async with llm_client(cfg, rec) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={
                "model": "smart",
                "messages": [{"role": "user", "content": "extract Ada 36"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "person", "strict": True, "schema": PERSON_SCHEMA},
                },
            },
        )
        assert response.status_code == 200
        assert response.json()["choices"][0]["message"]["content"] == '{"name": "Ada", "age": 36}'

        assert len(rec.calls) == 2
        repair_messages = rec.calls[1]["json"]["messages"]
        assert repair_messages[-2]["role"] == "assistant"
        assert repair_messages[-2]["content"] == '```json\n{"name": "Ada"}\n```'
        assert repair_messages[-1]["role"] == "user"
        assert "failed JSON Schema validation" in repair_messages[-1]["content"]
        assert "age" in repair_messages[-1]["content"]

        usage = (await client.get("/admin/usage", headers=AUTH_HEADERS)).json()["data"][0]
        assert usage["status"] == "success"
        assert usage["retries"] == 1


@pytest.mark.asyncio
async def test_structured_output_accepts_fenced_valid_json_and_returns_422_after_exhausted_retries(tmp_path):
    valid = Recorder(lambda req, body, idx: chat_response('```json\n{"name": "Ada", "age": 36}\n```'))
    cfg = config_for(tmp_path, settings(structured_output_retries=0))
    async with llm_client(cfg, valid) as client:
        ok = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={
                "model": "smart",
                "messages": [{"role": "user", "content": "x"}],
                "response_format": {"type": "json_schema", "json_schema": {"schema": PERSON_SCHEMA}},
            },
        )
        assert ok.status_code == 200

    invalid = Recorder(lambda req, body, idx: chat_response('{"name": "", "age": -1, "extra": true}'))
    cfg2 = config_for(tmp_path / "second", settings(structured_output_retries=0))
    async with llm_client(cfg2, invalid) as client:
        failed = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={
                "model": "smart",
                "messages": [{"role": "user", "content": "x"}],
                "response_format": {"type": "json_schema", "json_schema": {"schema": PERSON_SCHEMA}},
            },
        )
        assert failed.status_code == 422
        err = failed.json()["error"]
        assert err["type"] == "structured_output_error"
        assert err["code"] == "invalid_model_output"
        assert err["details"]["path"].startswith("$")
        assert len(invalid.calls) == 1

        usage = (await client.get("/admin/usage", headers=AUTH_HEADERS)).json()["data"][0]
        assert usage["status"] == "error"
        assert usage["status_code"] == 422
        assert usage["error_type"] == "structured_output_error"


@pytest.mark.asyncio
async def test_streaming_structured_output_is_passed_through_without_local_repair(tmp_path):
    stream_bytes = b"".join([sse_chunk("not-json"), b"data: [DONE]\n\n"])
    rec = Recorder(
        lambda req, body, idx: httpx.Response(
            200, content=stream_bytes, headers={"content-type": "text/event-stream"}
        )
    )
    cfg = config_for(tmp_path, settings(structured_output_retries=2))

    async with llm_client(cfg, rec) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={
                "model": "smart",
                "messages": [{"role": "user", "content": "x"}],
                "stream": True,
                "response_format": {"type": "json_schema", "json_schema": {"schema": PERSON_SCHEMA}},
            },
        )
        assert response.status_code == 200
        assert "not-json" in response.text
        assert len(rec.calls) == 1
        assert rec.calls[0]["json"]["response_format"]["type"] == "json_schema"


# ---------------------------------------------------------------------------
# 7. Prompt templates and versions
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prompt_versions_render_sandbox_and_injection(tmp_path):
    rec = Recorder(lambda req, body, idx: chat_response() if req.url.path.endswith("/chat/completions") else responses_response())
    cfg = config_for(tmp_path, settings())

    async with llm_client(cfg, rec) as client:
        v1 = await client.post(
            "/v1/prompts",
            headers=AUTH_HEADERS,
            json={
                "id": "code-reviewer",
                "name": "Code Reviewer",
                "role": "system",
                "content": "You review {{ language }} focusing on {{ focus }}.",
                "activate": True,
            },
        )
        assert v1.status_code == 201
        assert v1.json()["version"] == 1 and v1.json()["is_active"] is True

        v2 = await client.post(
            "/v1/prompts",
            headers=AUTH_HEADERS,
            json={
                "id": "code-reviewer",
                "name": "Code Reviewer v2",
                "content": "V2 {{ language }}",
                "activate": False,
            },
        )
        assert v2.status_code == 201
        assert v2.json()["version"] == 2 and v2.json()["is_active"] is False

        active = await client.get("/v1/prompts/code-reviewer", headers=AUTH_HEADERS)
        assert active.json()["version"] == 1
        explicit = await client.get("/v1/prompts/code-reviewer?version=2", headers=AUTH_HEADERS)
        assert explicit.json()["version"] == 2
        listed = await client.get("/v1/prompts", headers=AUTH_HEADERS)
        assert [p["version"] for p in listed.json()] == [2, 1]

        rendered = await client.post(
            "/v1/prompts/code-reviewer/render",
            headers=AUTH_HEADERS,
            json={"variables": {"language": "Python", "focus": "concurrency"}},
        )
        assert rendered.status_code == 200
        assert rendered.json()["content"] == "You review Python focusing on concurrency."

        missing_var = await client.post(
            "/v1/prompts/code-reviewer/render",
            headers=AUTH_HEADERS,
            json={"variables": {"language": "Python"}},
        )
        assert missing_var.status_code == 422
        assert missing_var.json()["error"]["code"] == "prompt_render_error"

        for bad_content in ("{{ 7 * 7 }}", "{{ __class__ }}"):
            created = await client.post(
                "/v1/prompts",
                headers=AUTH_HEADERS,
                json={"id": "unsafe", "name": "Unsafe", "content": bad_content, "activate": True},
            )
            assert created.status_code == 201
            bad = await client.post(
                "/v1/prompts/unsafe/render",
                headers=AUTH_HEADERS,
                json={"variables": {}},
            )
            assert bad.status_code == 422
            assert bad.json()["error"]["code"] == "prompt_render_error"

        chat = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={
                "model": "smart",
                "messages": [{"role": "user", "content": "review this"}],
                "gateway_prompt": {
                    "id": "code-reviewer",
                    "variables": {"language": "Python", "focus": "concurrency"},
                },
            },
        )
        assert chat.status_code == 200
        forwarded = rec.calls[0]["json"]
        assert "gateway_prompt" not in forwarded
        assert forwarded["messages"][0] == {
            "role": "system",
            "content": "You review Python focusing on concurrency.",
        }
        assert forwarded["messages"][-1] == {"role": "user", "content": "review this"}

        usage = (await client.get("/admin/usage", headers=AUTH_HEADERS)).json()["data"][0]
        assert usage["prompt_id"] == "code-reviewer"
        assert usage["prompt_version"] == 1

        appended = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={
                "model": "smart",
                "messages": [{"role": "user", "content": "review this"}],
                "gateway_prompt": {
                    "id": "code-reviewer",
                    "version": 2,
                    "variables": {"language": "Rust"},
                    "position": "append",
                },
            },
        )
        assert appended.status_code == 200
        assert rec.calls[1]["json"]["messages"][-1] == {"role": "system", "content": "V2 Rust"}

        responses = await client.post(
            "/v1/responses",
            headers=AUTH_HEADERS,
            json={
                "model": "smart",
                "input": "review",
                "instructions": "be brief",
                "gateway_prompt": {
                    "id": "code-reviewer",
                    "variables": {"language": "Go", "focus": "errors"},
                },
            },
        )
        assert responses.status_code == 200
        assert rec.calls[2]["json"]["instructions"].startswith("You review Go focusing on errors.")


# ---------------------------------------------------------------------------
# 8. Usage / cost ledger and admin endpoints
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_usage_cost_ledger_and_admin_endpoints(tmp_path):
    usage_payload = {
        "prompt_tokens": 1000,
        "completion_tokens": 500,
        "prompt_tokens_details": {"cached_tokens": 200},
    }
    rec = Recorder(lambda req, body, idx: chat_response("ok", usage=usage_payload))
    cfg = config_for(
        tmp_path,
        settings(
            pricing={
                "real-model": LLMPricingSettings(
                    input_per_million=2.0,
                    output_per_million=10.0,
                    cached_input_per_million=0.5,
                )
            }
        ),
    )

    async with llm_client(cfg, rec) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"model": "smart", "messages": [{"role": "user", "content": "bill me"}]},
        )
        assert response.status_code == 200

        admin = await client.get("/admin/usage?limit=20", headers=AUTH_HEADERS)
        assert admin.status_code == 200
        rows = admin.json()["data"]
        assert len(rows) == 1
        row = rows[0]
        assert row["request_id"] == response.headers["x-request-id"]
        assert row["endpoint"] == "/v1/chat/completions"
        assert row["requested_model"] == "smart"
        assert row["provider"] == "p1"
        assert row["upstream_model"] == "real-model"
        assert row["stream"] == 0
        assert row["status"] == "success"
        assert row["status_code"] == 200
        assert row["input_tokens"] == 1000
        assert row["output_tokens"] == 500
        assert row["cached_tokens"] == 200
        # (800 * 2.0 + 200 * 0.5 + 500 * 10.0) / 1_000_000
        assert row["cost_usd"] == pytest.approx(0.0067)
        assert row["retries"] == 0 and row["fallbacks"] == 0
        assert row["first_token_ms"] is None
        assert "bill me" not in json.dumps(row)

        routes = await client.get("/admin/routes", headers=AUTH_HEADERS)
        assert routes.status_code == 200
        body = routes.json()
        assert body["models"]["smart"]["strategy"] == "priority"
        assert body["models"]["smart"]["routes"][0]["provider"] == "p1"
        assert "circuits" in body


# ---------------------------------------------------------------------------
# 9. Unified error semantics
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unified_error_shapes_validation_and_upstream_502(tmp_path):
    def responder(req, body, idx):
        if body.get("model") == "real-model" and req.url.host.startswith("p1"):
            return error_response(500, "provider exploded")
        return chat_response()

    rec = Recorder(responder)
    cfg = config_for(tmp_path, settings(structured_output_retries=0))

    async with llm_client(cfg, rec) as client:
        validation = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"model": "smart"},  # missing messages
        )
        assert validation.status_code == 422
        err = validation.json()["error"]
        assert err["type"] == "invalid_request_error"
        assert err["code"] == "validation_error"
        assert err["param"] is None
        assert isinstance(err["details"], list) and err["details"]

        upstream = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"model": "smart", "messages": [{"role": "user", "content": "x"}]},
        )
        assert upstream.status_code == 502
        err = upstream.json()["error"]
        assert err["type"] == "upstream_error"
        assert "p1: HTTP 500" in err["message"]

        prompt_missing = await client.post(
            "/v1/prompts/missing/render",
            headers=AUTH_HEADERS,
            json={"variables": {}},
        )
        assert prompt_missing.status_code == 404
        assert prompt_missing.json()["error"]["code"] == "prompt_not_found"

        healthz = await client.get("/healthz")
        readyz = await client.get("/readyz")
        assert healthz.status_code == 200 and healthz.json()["status"] == "ok"
        assert readyz.status_code == 200 and readyz.json()["status"] == "ready"

        # Unknown gateway routes also use the unified OpenAI-style error shape.
        missing_route = await client.get("/v1/does-not-exist", headers=AUTH_HEADERS)
        assert missing_route.status_code == 404
        missing_err = missing_route.json()["error"]
        assert missing_err["type"] == "invalid_request_error"
        assert missing_err["code"] == "http_404"


# ---------------------------------------------------------------------------
# 10. Per-provider concurrency limits
# ---------------------------------------------------------------------------


class AsyncMockTransport(httpx.AsyncBaseTransport):
    def __init__(self, handler):
        self.handler = handler

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self.handler(request)


@pytest.mark.asyncio
async def test_provider_concurrency_limit_falls_back_to_next_provider(tmp_path):
    first_started = asyncio.Event()
    calls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host.startswith("p1"):
            first_started.set()
            await asyncio.sleep(0.3)
            return chat_response("from-p1")
        return chat_response("from-p2")

    cfg = config_for(
        tmp_path,
        settings(
            providers={"p1": provider("p1", max_concurrency=1), "p2": provider("p2")},
            models={
                "smart": LLMModelRouteSettings(strategy="priority", routes=[route("p1", "m1"), route("p2", "m2")])
            },
        ),
    )

    upstream_client = httpx.AsyncClient(transport=AsyncMockTransport(handler))
    try:
        async with gateway_client(cfg, llm_http_client=upstream_client) as client:
            task1 = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    headers=AUTH_HEADERS,
                    json={"model": "smart", "messages": [{"role": "user", "content": "first"}]},
                )
            )
            await asyncio.wait_for(first_started.wait(), timeout=5)
            second = await client.post(
                "/v1/chat/completions",
                headers=AUTH_HEADERS,
                json={"model": "smart", "messages": [{"role": "user", "content": "second"}]},
            )
            first = await task1
            assert first.status_code == 200
            assert first.json()["choices"][0]["message"]["content"] == "from-p1"
            assert second.status_code == 200
            assert second.json()["choices"][0]["message"]["content"] == "from-p2"

            usage = (await client.get("/admin/usage?limit=20", headers=AUTH_HEADERS)).json()["data"]
            by_provider = {row["provider"]: row for row in usage}
            assert len(usage) == 2
            assert by_provider["p1"]["fallbacks"] == 0
            assert by_provider["p2"]["fallbacks"] == 1
            assert by_provider["p2"]["status"] == "success"
    finally:
        await upstream_client.aclose()

    assert calls == ["p1.test", "p2.test"]


@pytest.mark.asyncio
async def test_provider_concurrency_limit_returns_503_when_no_fallback(tmp_path):
    first_started = asyncio.Event()
    calls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        first_started.set()
        await asyncio.sleep(0.3)
        return chat_response("slow")

    cfg = config_for(
        tmp_path,
        settings(
            providers={"p1": provider("p1", max_concurrency=1)},
            concurrency=LLMConcurrencySettings(max_per_provider=1),
        ),
    )

    upstream_client = httpx.AsyncClient(transport=AsyncMockTransport(handler))
    try:
        async with gateway_client(cfg, llm_http_client=upstream_client) as client:
            task1 = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    headers=AUTH_HEADERS,
                    json={"model": "smart", "messages": [{"role": "user", "content": "first"}]},
                )
            )
            await asyncio.wait_for(first_started.wait(), timeout=5)
            blocked = await client.post(
                "/v1/chat/completions",
                headers=AUTH_HEADERS,
                json={"model": "smart", "messages": [{"role": "user", "content": "second"}]},
            )
            first = await task1
            assert first.status_code == 200
            assert blocked.status_code == 503
            err = blocked.json()["error"]
            assert err["type"] == "upstream_error"
            assert "concurrency limit reached" in err["message"]
    finally:
        await upstream_client.aclose()

    assert calls == ["p1.test"]


# ---------------------------------------------------------------------------
# 11. Usage budgets
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_usage_budget_blocks_requests_over_token_limit(tmp_path):
    rec = Recorder(lambda req, body, idx: chat_response())
    cfg = config_for(
        tmp_path,
        settings(budget=LLMBudgetSettings(enabled=True, window_seconds=3600, max_total_tokens=20)),
    )

    async with llm_client(cfg, rec) as client:
        payload = {"model": "smart", "messages": [{"role": "user", "content": "x"}]}
        for _ in range(2):
            response = await client.post("/v1/chat/completions", headers=AUTH_HEADERS, json=payload)
            assert response.status_code == 200

        # Ledger already holds 2 * (10 input + 5 output) = 30 tokens in the window.
        blocked = await client.post("/v1/chat/completions", headers=AUTH_HEADERS, json=payload)
        assert blocked.status_code == 429
        err = blocked.json()["error"]
        assert err["type"] == "rate_limit_error"
        assert err["code"] == "budget_exceeded"
        assert err["details"]["total_tokens"] == 30
        assert err["details"]["max_total_tokens"] == 20
        assert err["details"]["window_seconds"] == 3600
        assert int(blocked.headers["retry-after"]) >= 1

        # Blocked requests never reach upstream; the ledger keeps one error row
        # (status 429, zero tokens/cost) so throttling pressure is observable.
        usage = (await client.get("/admin/usage?limit=20", headers=AUTH_HEADERS)).json()["data"]
        assert len(usage) == 3
        blocked_row = usage[0]
        assert blocked_row["status"] == "error"
        assert blocked_row["status_code"] == 429
        assert blocked_row["error_type"] == "rate_limit_error"
        assert "budget" in blocked_row["error_message"]
        assert blocked_row["input_tokens"] == 0 and blocked_row["output_tokens"] == 0
        assert blocked_row["cost_usd"] == 0

    assert len(rec.calls) == 2


@pytest.mark.asyncio
async def test_usage_budget_cost_limit_and_default_disabled(tmp_path):
    usage_payload = {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500}
    rec = Recorder(lambda req, body, idx: chat_response(usage=usage_payload))
    cfg = config_for(
        tmp_path,
        settings(
            pricing={"real-model": LLMPricingSettings(input_per_million=2.0, output_per_million=10.0)},
            budget=LLMBudgetSettings(enabled=True, window_seconds=3600, max_cost_usd=0.0001),
        ),
    )

    async with llm_client(cfg, rec) as client:
        payload = {"model": "smart", "messages": [{"role": "user", "content": "x"}]}
        first = await client.post("/v1/chat/completions", headers=AUTH_HEADERS, json=payload)
        assert first.status_code == 200
        # (1000 * 2 + 500 * 10) / 1e6 = 0.007 USD > 0.0001
        blocked = await client.post("/v1/chat/completions", headers=AUTH_HEADERS, json=payload)
        assert blocked.status_code == 429
        err = blocked.json()["error"]
        assert err["code"] == "budget_exceeded"
        assert err["details"]["cost_usd"] == pytest.approx(0.007)
        assert "cost" in err["message"]

        routes = await client.get("/admin/routes", headers=AUTH_HEADERS)
        assert routes.status_code == 200
        assert routes.json()["budget"]["enabled"] is True
        assert routes.json()["budget"]["max_cost_usd"] == pytest.approx(0.0001)

    assert len(rec.calls) == 1

    # Defaults: budget and concurrency are present but budget is disabled.
    rec2 = Recorder(lambda req, body, idx: chat_response())
    cfg2 = config_for(tmp_path / "defaults", settings())
    async with llm_client(cfg2, rec2) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers=AUTH_HEADERS,
            json={"model": "smart", "messages": [{"role": "user", "content": "x"}]},
        )
        assert response.status_code == 200
        routes = await client.get("/admin/routes", headers=AUTH_HEADERS)
        assert routes.json()["budget"]["enabled"] is False
        assert routes.json()["concurrency"]["max_per_provider"] == 10

    assert len(rec2.calls) == 1
