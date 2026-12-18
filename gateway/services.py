"""Core services for the OpenAI-compatible LLM Gateway.

Implements prompt template versioning and sandboxed rendering, structured
output validation/repair, the usage/cost ledger and stream checkpoints, and
the request orchestration loop (retry, fallback, streaming, unified errors).
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, AsyncIterator

import httpx
from fastapi import Request
from fastapi.encoders import jsonable_encoder
from fastapi.exception_handlers import http_exception_handler, request_validation_exception_handler
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .agent_runtime import LLMUpstreamClient
from .config import LLMGatewaySettings
from .models import LLMPromptCreate, LLMPromptRecord
from .runtime import LLMModelRouter
from .utils import (
    LLMGatewayError,
    LLMStructuredOutputError,
    LLMUpstreamError,
    llm_error_payload,
    utc_now,
)

__all__ = [
    "LLMGatewayError",
    "LLMGatewayService",
    "LLMModelRouter",
    "LLMPromptCreate",
    "LLMPromptRecord",
    "LLMPromptRepository",
    "LLMStructuredOutputError",
    "LLMUpstreamClient",
    "LLMUpstreamError",
    "LLMUsageEvent",
    "LLMUsageRepository",
    "llm_content_from_response",
    "llm_error_payload",
    "llm_gateway_error_handler",
    "llm_http_exception_handler",
    "llm_repair_instruction",
    "llm_schema_from_request",
    "llm_usage_from_payload",
    "llm_validate_response",
    "llm_validation_exception_handler",
]


def _is_llm_gateway_path(path: str) -> bool:
    return path.startswith("/v1/") or path.startswith("/admin/") or path in ("/v1", "/admin")


# ---------------------------------------------------------------------------
# Unified error handlers (OpenAI-style error object)
# ---------------------------------------------------------------------------


async def llm_gateway_error_handler(_: Request, error: LLMGatewayError) -> JSONResponse:
    headers = None
    if error.retry_after is not None or error.status_code == 429:
        headers = {"Retry-After": str(error.retry_after or 1)}
    return JSONResponse(llm_error_payload(error), status_code=error.status_code, headers=headers)


async def llm_validation_exception_handler(request: Request, exc: Any) -> JSONResponse:
    if _is_llm_gateway_path(request.url.path):
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": "Invalid request",
                    "type": "invalid_request_error",
                    "param": None,
                    "code": "validation_error",
                    "details": jsonable_encoder(exc.errors()),
                }
            },
        )
    return await request_validation_exception_handler(request, exc)


async def llm_http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    if _is_llm_gateway_path(request.url.path):
        status_code = int(exc.status_code)
        error = LLMGatewayError(
            str(exc.detail),
            status_code=status_code,
            error_type="invalid_request_error" if status_code < 500 else "gateway_error",
            code=f"http_{status_code}",
        )
        return JSONResponse(llm_error_payload(error), status_code=status_code)
    return await http_exception_handler(request, exc)


# ---------------------------------------------------------------------------
# Prompt templates with strict, sandboxed variable rendering
# ---------------------------------------------------------------------------

_TEMPLATE_TOKEN_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)\s*\}\}")


def _render_safe_template(content: str, variables: dict[str, Any]) -> str:
    """Render only ``{{ var }}`` / ``{{ a.b }}``; no expressions, filters or dunders."""

    def lookup(path: str) -> Any:
        current: Any = variables
        for part in path.split("."):
            if part.startswith("__"):
                raise KeyError(path)
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                raise KeyError(path)
        return current

    def replace(match: re.Match[str]) -> str:
        path = match.group(1)
        try:
            value = lookup(path)
        except KeyError as exc:
            raise ValueError(f"Missing template variable: {path}") from exc
        return "" if value is None else str(value)

    rendered = _TEMPLATE_TOKEN_RE.sub(replace, content)
    leftover = _TEMPLATE_TOKEN_RE.sub("", content)
    if "{{" in leftover or "}}" in leftover:
        raise ValueError("Unsupported template syntax")
    return rendered


class LLMPromptRepository:
    def __init__(self, db: Any) -> None:
        self._db = db

    @staticmethod
    def _record(row: dict[str, Any]) -> LLMPromptRecord:
        return LLMPromptRecord(
            id=str(row["id"]),
            version=int(row["version"]),
            name=str(row["name"]),
            description=row.get("description"),
            role=str(row["role"]),
            content=str(row["content"]),
            is_active=bool(row.get("is_active")),
            created_at=str(row.get("created_at") or ""),
        )

    async def create_version(self, prompt: LLMPromptCreate) -> LLMPromptRecord:
        now = utc_now()
        row = await self._db.query_one(
            "SELECT COALESCE(MAX(version), 0) + 1 AS next_version FROM llm_prompts WHERE id = ?",
            (prompt.id,),
        )
        version = int(row["next_version"]) if row else 1
        if prompt.activate:
            await self._db.execute("UPDATE llm_prompts SET is_active = 0 WHERE id = ?", (prompt.id,))
        await self._db.execute(
            "INSERT INTO llm_prompts (id, version, name, description, role, content, is_active, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                prompt.id,
                version,
                prompt.name,
                prompt.description,
                prompt.role,
                prompt.content,
                int(prompt.activate),
                now,
            ),
        )
        return LLMPromptRecord(
            id=prompt.id,
            version=version,
            name=prompt.name,
            description=prompt.description,
            role=prompt.role,
            content=prompt.content,
            is_active=prompt.activate,
            created_at=now,
        )

    async def get(self, prompt_id: str, version: int | None = None) -> LLMPromptRecord:
        if version is None:
            row = await self._db.query_one(
                "SELECT * FROM llm_prompts WHERE id = ? AND is_active = 1 ORDER BY version DESC LIMIT 1",
                (prompt_id,),
            )
        else:
            row = await self._db.query_one(
                "SELECT * FROM llm_prompts WHERE id = ? AND version = ?",
                (prompt_id, version),
            )
        if row is None:
            raise LLMGatewayError(
                f"Prompt {prompt_id!r} version {version or 'active'} was not found",
                status_code=404,
                error_type="invalid_request_error",
                code="prompt_not_found",
            )
        return self._record(row)

    async def list(self) -> list[LLMPromptRecord]:
        rows = await self._db.query_all("SELECT * FROM llm_prompts ORDER BY id, version DESC")
        return [self._record(row) for row in rows]

    async def render(
        self, prompt_id: str, variables: dict[str, Any], version: int | None = None
    ) -> tuple[LLMPromptRecord, str]:
        prompt = await self.get(prompt_id, version)
        try:
            rendered = _render_safe_template(prompt.content, variables)
        except Exception as exc:
            raise LLMGatewayError(
                f"Prompt rendering failed: {exc}",
                status_code=422,
                error_type="invalid_request_error",
                code="prompt_render_error",
            ) from exc
        return prompt, rendered


# ---------------------------------------------------------------------------
# Structured output validation and repair (non-streaming only)
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def llm_schema_from_request(api: str, body: dict[str, Any]) -> dict[str, Any] | None:
    if api == "chat":
        response_format = body.get("response_format") or {}
        if not isinstance(response_format, dict) or response_format.get("type") != "json_schema":
            return None
        schema = (response_format.get("json_schema") or {}).get("schema")
        return schema if isinstance(schema, dict) else None
    text_format = (body.get("text") or {}).get("format") or {}
    if not isinstance(text_format, dict) or text_format.get("type") != "json_schema":
        return None
    schema = text_format.get("schema")
    return schema if isinstance(schema, dict) else None


def llm_content_from_response(api: str, payload: dict[str, Any]) -> str:
    try:
        if api == "chat":
            content = payload["choices"][0]["message"]["content"]
            if isinstance(content, str):
                return content
        else:
            if isinstance(payload.get("output_text"), str):
                return payload["output_text"]
            for output in payload.get("output", []):
                for item in output.get("content", []):
                    if item.get("type") in {"output_text", "text"} and isinstance(item.get("text"), str):
                        return item["text"]
    except (KeyError, IndexError, TypeError):
        pass
    raise LLMStructuredOutputError("Could not find textual model output to validate")


def _json_type_matches(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "null":
        return value is None
    return True


def _validate_json_schema(instance: Any, schema: Any, path: str = "$") -> None:
    if not isinstance(schema, dict):
        return
    expected = schema.get("type")
    if expected is not None:
        types = expected if isinstance(expected, list) else [expected]
        if not any(_json_type_matches(instance, str(t)) for t in types):
            raise LLMStructuredOutputError(
                "Model output does not match the requested JSON Schema",
                details={"path": path, "message": f"expected type {expected!r}"},
            )
    if "enum" in schema and instance not in schema["enum"]:
        raise LLMStructuredOutputError(
            "Model output does not match the requested JSON Schema",
            details={"path": path, "message": f"value {instance!r} is not in enum"},
        )
    if isinstance(instance, dict):
        properties = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        for key in schema.get("required") or []:
            if key not in instance:
                raise LLMStructuredOutputError(
                    "Model output does not match the requested JSON Schema",
                    details={"path": path, "message": f"'{key}' is a required property"},
                )
        if schema.get("additionalProperties") is False:
            unknown = sorted(set(instance) - set(properties))
            if unknown:
                raise LLMStructuredOutputError(
                    "Model output does not match the requested JSON Schema",
                    details={"path": path, "message": f"additional properties not allowed: {unknown}"},
                )
        for key, value in instance.items():
            if key in properties:
                _validate_json_schema(value, properties[key], f"{path}.{key}")
    if isinstance(instance, list):
        if isinstance(schema.get("minItems"), int) and len(instance) < schema["minItems"]:
            raise LLMStructuredOutputError(
                "Model output does not match the requested JSON Schema",
                details={"path": path, "message": f"expected at least {schema['minItems']} items"},
            )
        if isinstance(schema.get("maxItems"), int) and len(instance) > schema["maxItems"]:
            raise LLMStructuredOutputError(
                "Model output does not match the requested JSON Schema",
                details={"path": path, "message": f"expected at most {schema['maxItems']} items"},
            )
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(instance):
                _validate_json_schema(item, item_schema, f"{path}[{index}]")
    if isinstance(instance, str):
        if isinstance(schema.get("minLength"), int) and len(instance) < schema["minLength"]:
            raise LLMStructuredOutputError(
                "Model output does not match the requested JSON Schema",
                details={"path": path, "message": f"expected minLength {schema['minLength']}"},
            )
        if isinstance(schema.get("maxLength"), int) and len(instance) > schema["maxLength"]:
            raise LLMStructuredOutputError(
                "Model output does not match the requested JSON Schema",
                details={"path": path, "message": f"expected maxLength {schema['maxLength']}"},
            )
        if isinstance(schema.get("pattern"), str) and re.search(schema["pattern"], instance) is None:
            raise LLMStructuredOutputError(
                "Model output does not match the requested JSON Schema",
                details={"path": path, "message": f"does not match pattern {schema['pattern']!r}"},
            )
    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if isinstance(schema.get("minimum"), (int, float)) and instance < schema["minimum"]:
            raise LLMStructuredOutputError(
                "Model output does not match the requested JSON Schema",
                details={"path": path, "message": f"expected minimum {schema['minimum']}"},
            )
        if isinstance(schema.get("maximum"), (int, float)) and instance > schema["maximum"]:
            raise LLMStructuredOutputError(
                "Model output does not match the requested JSON Schema",
                details={"path": path, "message": f"expected maximum {schema['maximum']}"},
            )
    for sub_schema in schema.get("allOf") or []:
        _validate_json_schema(instance, sub_schema, path)
    if schema.get("anyOf"):
        matched = False
        for sub_schema in schema["anyOf"]:
            try:
                _validate_json_schema(instance, sub_schema, path)
                matched = True
                break
            except LLMStructuredOutputError:
                continue
        if not matched:
            raise LLMStructuredOutputError(
                "Model output does not match the requested JSON Schema",
                details={"path": path, "message": "value does not match any anyOf schema"},
            )


def llm_validate_response(api: str, payload: dict[str, Any], schema: dict[str, Any]) -> Any:
    content = llm_content_from_response(api, payload)
    fenced = _FENCE_RE.match(content)
    if fenced:
        content = fenced.group(1)
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        raise LLMStructuredOutputError(
            "Model output is not valid JSON",
            details={"line": exc.lineno, "column": exc.colno, "message": exc.msg},
        ) from exc
    _validate_json_schema(parsed, schema)
    return parsed


def llm_repair_instruction(error: LLMStructuredOutputError, schema: dict[str, Any]) -> str:
    return (
        "Your previous response failed JSON Schema validation. Return only corrected JSON, "
        "with no Markdown fences or explanation.\n"
        f"Validation error: {error.message}; details={json.dumps(error.details, ensure_ascii=False)}\n"
        f"Required schema: {json.dumps(schema, ensure_ascii=False)}"
    )


# ---------------------------------------------------------------------------
# Usage / cost ledger and stream checkpoints
# ---------------------------------------------------------------------------


@dataclass
class LLMUsageEvent:
    request_id: str
    api_key_hash: str
    endpoint: str
    requested_model: str
    provider: str | None = None
    upstream_model: str | None = None
    stream: bool = False
    status: str = "success"
    status_code: int = 200
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    first_token_ms: float | None = None
    retries: int = 0
    fallbacks: int = 0
    error_type: str | None = None
    error_message: str | None = None
    prompt_id: str | None = None
    prompt_version: int | None = None
    metadata: dict[str, Any] | None = None


def llm_usage_from_payload(payload: dict[str, Any]) -> tuple[int, int, int]:
    usage = payload.get("usage") or {}
    input_tokens = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
    output_tokens = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
    details = usage.get("prompt_tokens_details", usage.get("input_tokens_details", {})) or {}
    cached_tokens = int(details.get("cached_tokens", 0) or 0)
    return input_tokens, output_tokens, cached_tokens


class LLMUsageRepository:
    def __init__(self, db: Any, settings: LLMGatewaySettings) -> None:
        self._db = db
        self.settings = settings

    def calculate_cost(self, model: str, input_tokens: int, output_tokens: int, cached_tokens: int = 0) -> float:
        price = self.settings.pricing.get(model)
        if price is None:
            return 0.0
        fresh_input = max(0, input_tokens - cached_tokens)
        cached_rate = price.cached_input_per_million
        if cached_rate is None:
            cached_rate = price.input_per_million
        cost = fresh_input * price.input_per_million / 1_000_000
        cost += cached_tokens * cached_rate / 1_000_000
        cost += output_tokens * price.output_per_million / 1_000_000
        return round(cost, 10)

    async def record(self, event: LLMUsageEvent) -> None:
        metadata_json = json.dumps(event.metadata, ensure_ascii=False) if event.metadata else None
        await self._db.execute(
            """
            INSERT OR REPLACE INTO llm_usage_events (
                request_id, created_at, api_key_hash, endpoint, requested_model, provider, upstream_model,
                stream, status, status_code, input_tokens, output_tokens, cached_tokens, cost_usd,
                latency_ms, first_token_ms, retries, fallbacks, error_type, error_message,
                prompt_id, prompt_version, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.request_id,
                utc_now(),
                event.api_key_hash,
                event.endpoint,
                event.requested_model,
                event.provider,
                event.upstream_model,
                int(event.stream),
                event.status,
                event.status_code,
                event.input_tokens,
                event.output_tokens,
                event.cached_tokens,
                event.cost_usd,
                event.latency_ms,
                event.first_token_ms,
                event.retries,
                event.fallbacks,
                event.error_type,
                event.error_message,
                event.prompt_id,
                event.prompt_version,
                metadata_json,
            ),
        )

    async def recent(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = await self._db.query_all(
            "SELECT * FROM llm_usage_events ORDER BY created_at DESC LIMIT ?",
            (min(limit, 1000),),
        )
        return rows

    async def window_totals(self, identity: str, window_seconds: int) -> dict[str, Any]:
        """Aggregate cost/tokens for a caller within a sliding window (budget checks)."""
        window_start = (datetime.now(UTC) - timedelta(seconds=window_seconds)).isoformat()
        row = await self._db.query_one(
            """
            SELECT COALESCE(SUM(cost_usd), 0) AS cost,
                   COALESCE(SUM(input_tokens + output_tokens), 0) AS tokens,
                   MIN(created_at) AS earliest
            FROM llm_usage_events
            WHERE api_key_hash = ? AND created_at >= ?
            """,
            (identity, window_start),
        )
        return row or {"cost": 0, "tokens": 0, "earliest": None}

    async def save_checkpoint(self, request_id: str, api: str, model: str, status: str, content: str) -> None:
        await self._db.execute(
            """
            INSERT INTO llm_stream_checkpoints(request_id, api, model, status, content, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(request_id) DO UPDATE SET
                status = excluded.status,
                content = excluded.content,
                updated_at = excluded.updated_at
            """,
            (request_id, api, model, status, content, utc_now()),
        )

    async def get_checkpoint(self, request_id: str) -> dict[str, Any] | None:
        return await self._db.query_one(
            "SELECT request_id, api, model, status, content, updated_at FROM llm_stream_checkpoints WHERE request_id = ?",
            (request_id,),
        )


# ---------------------------------------------------------------------------
# Gateway orchestration: protocol handling, retries, fallback, streaming
# ---------------------------------------------------------------------------


class LLMGatewayService:
    def __init__(
        self,
        settings: LLMGatewaySettings,
        router: LLMModelRouter,
        upstream: LLMUpstreamClient,
        prompts: LLMPromptRepository,
        usage: LLMUsageRepository,
    ) -> None:
        self.settings = settings
        self.router = router
        self.upstream = upstream
        self.prompts = prompts
        self.usage = usage

    async def prepare_body(
        self,
        api: str,
        raw_body: dict[str, Any],
        prompt_ref: Any,
    ) -> tuple[dict[str, Any], tuple[str | None, int | None]]:
        body = dict(raw_body)
        body.pop("gateway_prompt", None)
        if prompt_ref is None:
            return body, (None, None)
        prompt, rendered = await self.prompts.render(prompt_ref.id, prompt_ref.variables, prompt_ref.version)
        if api == "chat":
            message = {"role": prompt.role, "content": rendered}
            messages = list(body.get("messages", []))
            if prompt_ref.position == "append":
                messages.append(message)
            else:
                messages.insert(0, message)
            body["messages"] = messages
        else:
            existing = body.get("instructions")
            body["instructions"] = f"{rendered}\n\n{existing}" if existing else rendered
        return body, (prompt.id, prompt.version)

    async def call_json(
        self,
        api: str,
        body: dict[str, Any],
        identity: str,
        prompt_meta: tuple[str | None, int | None],
    ) -> tuple[dict[str, Any], str]:
        request_id = f"req_{uuid.uuid4().hex}"
        started = time.perf_counter()
        requested_model = str(body.get("model"))
        event = LLMUsageEvent(
            request_id=request_id,
            api_key_hash=identity,
            endpoint=f"/v1/{'chat/completions' if api == 'chat' else 'responses'}",
            requested_model=requested_model,
            prompt_id=prompt_meta[0],
            prompt_version=prompt_meta[1],
        )
        schema = llm_schema_from_request(api, body)
        working_body = dict(body)
        last_error: LLMGatewayError | None = None
        structured_attempt = 0
        try:
            await self._enforce_budget(identity)
            while True:
                result: dict[str, Any] | None = None
                selected: Any = None
                candidates = self.router.candidates(requested_model, api)
                for route_index, target in enumerate(candidates):
                    selected = target
                    upstream_body = {**working_body, "model": target.model, "stream": False}
                    for attempt in range(self.settings.retry.max_attempts_per_route):
                        try:
                            result = await self.upstream.request_json(
                                target.provider,
                                "/v1/chat/completions" if api == "chat" else "/v1/responses",
                                upstream_body,
                                request_id,
                            )
                            self.router.record_success(target.provider)
                            input_tokens, output_tokens, cached_tokens = llm_usage_from_payload(result)
                            event.input_tokens += input_tokens
                            event.output_tokens += output_tokens
                            event.cached_tokens += cached_tokens
                            break
                        except LLMUpstreamError as exc:
                            last_error = exc
                            self.router.record_failure(target.provider)
                            if not exc.retryable or attempt + 1 >= self.settings.retry.max_attempts_per_route:
                                break
                            event.retries += 1
                            await self._backoff(attempt)
                    if result is not None:
                        event.fallbacks = route_index
                        break
                if result is None or selected is None:
                    raise last_error or LLMGatewayError("All upstream routes failed", status_code=502)

                event.provider = selected.provider
                event.upstream_model = selected.model
                if schema is None:
                    return result, request_id
                try:
                    llm_validate_response(api, result, schema)
                    return result, request_id
                except LLMStructuredOutputError as exc:
                    if structured_attempt >= self.settings.structured_output_retries:
                        raise
                    structured_attempt += 1
                    event.retries += 1
                    working_body = self._body_with_repair(
                        api, working_body, result, llm_repair_instruction(exc, schema)
                    )
        except LLMGatewayError as exc:
            event.status = "error"
            event.status_code = exc.status_code
            event.error_type = exc.error_type
            event.error_message = exc.message
            raise
        finally:
            event.latency_ms = round((time.perf_counter() - started) * 1000, 3)
            if event.upstream_model:
                event.cost_usd = self.usage.calculate_cost(
                    event.upstream_model, event.input_tokens, event.output_tokens, event.cached_tokens
                )
            await self._record_usage_safely(event)

    async def stream(
        self,
        api: str,
        body: dict[str, Any],
        identity: str,
        prompt_meta: tuple[str | None, int | None],
        client_request: Request,
    ) -> tuple[AsyncIterator[bytes], str]:
        request_id = f"req_{uuid.uuid4().hex}"
        requested_model = str(body.get("model"))
        event = LLMUsageEvent(
            request_id=request_id,
            api_key_hash=identity,
            endpoint=f"/v1/{'chat/completions' if api == 'chat' else 'responses'}",
            requested_model=requested_model,
            stream=True,
            prompt_id=prompt_meta[0],
            prompt_version=prompt_meta[1],
        )
        # Budget and alias/route resolution are enforced before the SSE
        # response is opened so failures still return unified JSON errors.
        resolve_started = time.perf_counter()
        try:
            await self._enforce_budget(identity)
            candidates = self.router.candidates(requested_model, api)
        except LLMGatewayError as exc:
            event.status = "error"
            event.status_code = exc.status_code
            event.error_type = exc.error_type
            event.error_message = exc.message
            event.latency_ms = round((time.perf_counter() - resolve_started) * 1000, 3)
            await self._record_usage_safely(event)
            raise

        async def generate() -> AsyncIterator[bytes]:
            started = time.perf_counter()
            emitted = False
            completed = False
            last_error: LLMGatewayError | None = None
            checkpoint_content = ""
            last_checkpoint_flush = started
            try:
                for route_index, target in enumerate(candidates):
                    upstream_body = {**body, "model": target.model, "stream": True}
                    for attempt in range(self.settings.retry.max_attempts_per_route):
                        opened: httpx.Response | None = None
                        try:
                            opened = await self.upstream.open_stream(
                                target.provider,
                                "/v1/chat/completions" if api == "chat" else "/v1/responses",
                                upstream_body,
                                request_id,
                            )
                            event.provider = target.provider
                            event.upstream_model = target.model
                            event.fallbacks = route_index
                            parse_buffer = ""
                            async for chunk in opened.aiter_bytes():
                                if await client_request.is_disconnected():
                                    event.status = "cancelled"
                                    event.status_code = 499
                                    return
                                if chunk and not emitted:
                                    emitted = True
                                    event.first_token_ms = round((time.perf_counter() - started) * 1000, 3)
                                parse_buffer += chunk.decode("utf-8", errors="ignore")
                                parse_buffer, delta = self._collect_stream_data(parse_buffer, event)
                                if self.settings.stream_checkpoint.enabled and delta:
                                    checkpoint_content = (checkpoint_content + delta)[
                                        -self.settings.stream_checkpoint.max_chars :
                                    ]
                                    now = time.perf_counter()
                                    if now - last_checkpoint_flush >= self.settings.stream_checkpoint.flush_interval_seconds:
                                        await self._save_checkpoint_safely(
                                            request_id, api, requested_model, "streaming", checkpoint_content
                                        )
                                        last_checkpoint_flush = now
                                yield chunk
                            self.router.record_success(target.provider)
                            completed = True
                            return
                        except (LLMUpstreamError, httpx.HTTPError) as exc:
                            if isinstance(exc, LLMUpstreamError):
                                upstream_error = exc
                            else:
                                upstream_error = LLMUpstreamError(
                                    f"{target.provider}: stream interrupted: {type(exc).__name__}",
                                    retryable=not emitted,
                                )
                            last_error = upstream_error
                            self.router.record_failure(target.provider)
                            if emitted:
                                event.status = "error"
                                event.status_code = 502
                                event.error_type = "stream_error"
                                event.error_message = upstream_error.message
                                yield self._sse_error(upstream_error)
                                yield b"data: [DONE]\n\n"
                                return
                            if (
                                not upstream_error.retryable
                                or attempt + 1 >= self.settings.retry.max_attempts_per_route
                            ):
                                break
                            event.retries += 1
                            await self._backoff(attempt)
                        finally:
                            if opened is not None:
                                await opened.aclose()
                error = last_error or LLMGatewayError("All upstream routes failed", status_code=502)
                event.status = "error"
                event.status_code = error.status_code
                event.error_type = error.error_type
                event.error_message = error.message
                yield self._sse_error(error)
                yield b"data: [DONE]\n\n"
            except asyncio.CancelledError:
                event.status = "cancelled"
                event.status_code = 499
                raise
            except LLMGatewayError as exc:
                event.status = "error"
                event.status_code = exc.status_code
                event.error_type = exc.error_type
                event.error_message = exc.message
                yield self._sse_error(exc)
                yield b"data: [DONE]\n\n"
            finally:
                if completed:
                    event.status = "success"
                    event.status_code = 200
                event.latency_ms = round((time.perf_counter() - started) * 1000, 3)
                if event.upstream_model:
                    event.cost_usd = self.usage.calculate_cost(
                        event.upstream_model, event.input_tokens, event.output_tokens, event.cached_tokens
                    )
                if self.settings.stream_checkpoint.enabled:
                    await self._save_checkpoint_safely(
                        request_id, api, requested_model, event.status, checkpoint_content
                    )
                await self._record_usage_safely(event)

        return generate(), request_id

    async def _backoff(self, attempt: int) -> None:
        base = self.settings.retry.base_delay_seconds * (2**attempt)
        delay = min(base, self.settings.retry.max_delay_seconds)
        if delay > 0:
            await asyncio.sleep(delay * random.uniform(0.75, 1.25))

    async def _enforce_budget(self, identity: str) -> None:
        """Reject requests once the caller exceeds the sliding-window budget."""
        budget = self.settings.budget
        if not budget.enabled:
            return
        if budget.max_cost_usd is None and budget.max_total_tokens is None:
            return
        row = await self.usage.window_totals(identity, budget.window_seconds)
        cost = float(row.get("cost") or 0)
        tokens = int(row.get("tokens") or 0)
        if budget.max_cost_usd is not None and cost >= budget.max_cost_usd:
            reason = f"cost {cost:.6f} USD >= {budget.max_cost_usd}"
        elif budget.max_total_tokens is not None and tokens >= budget.max_total_tokens:
            reason = f"tokens {tokens} >= {budget.max_total_tokens}"
        else:
            return
        retry_after = budget.window_seconds
        earliest = row.get("earliest")
        if earliest:
            try:
                retry_after = max(
                    1,
                    int(
                        (
                            datetime.fromisoformat(str(earliest))
                            + timedelta(seconds=budget.window_seconds)
                            - datetime.now(UTC)
                        ).total_seconds()
                    )
                    + 1,
                )
            except (TypeError, ValueError):
                pass
        raise LLMGatewayError(
            f"Usage budget exceeded: {reason}",
            status_code=429,
            error_type="rate_limit_error",
            code="budget_exceeded",
            retry_after=retry_after,
            details={
                "window_seconds": budget.window_seconds,
                "cost_usd": cost,
                "total_tokens": tokens,
                "max_cost_usd": budget.max_cost_usd,
                "max_total_tokens": budget.max_total_tokens,
            },
        )

    async def _record_usage_safely(self, event: LLMUsageEvent) -> None:
        try:
            await self.usage.record(event)
        except Exception:
            pass

    async def _save_checkpoint_safely(
        self, request_id: str, api: str, model: str, status: str, content: str
    ) -> None:
        try:
            await self.usage.save_checkpoint(request_id, api, model, status, content)
        except Exception:
            pass

    @staticmethod
    def _body_with_repair(api: str, body: dict[str, Any], response: dict[str, Any], instruction: str) -> dict[str, Any]:
        repaired = dict(body)
        previous = llm_content_from_response(api, response)
        if api == "chat":
            repaired["messages"] = [
                *body.get("messages", []),
                {"role": "assistant", "content": previous},
                {"role": "user", "content": instruction},
            ]
        else:
            original = body.get("input", "")
            items = list(original) if isinstance(original, list) else [{"role": "user", "content": original}]
            repaired["input"] = [
                *items,
                {"role": "assistant", "content": previous},
                {"role": "user", "content": instruction},
            ]
        return repaired

    @staticmethod
    def _collect_stream_data(buffer: str, event: LLMUsageEvent) -> tuple[str, str]:
        buffer = buffer.replace("\r\n", "\n")
        text_parts: list[str] = []
        while "\n\n" in buffer:
            raw_event, buffer = buffer.split("\n\n", 1)
            for line in raw_event.splitlines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                try:
                    payload = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, dict):
                    continue
                usage_payload = payload.get("response", payload)
                if isinstance(usage_payload, dict):
                    input_tokens, output_tokens, cached_tokens = llm_usage_from_payload(usage_payload)
                    if input_tokens or output_tokens:
                        event.input_tokens = input_tokens
                        event.output_tokens = output_tokens
                        event.cached_tokens = cached_tokens
                choices = payload.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    content = (choices[0].get("delta") or {}).get("content")
                    if isinstance(content, str):
                        text_parts.append(content)
                if payload.get("type") == "response.output_text.delta":
                    delta = payload.get("delta")
                    if isinstance(delta, str):
                        text_parts.append(delta)
        return buffer[-65536:], "".join(text_parts)

    @staticmethod
    def _sse_error(error: LLMGatewayError) -> bytes:
        return f"data: {json.dumps(llm_error_payload(error), ensure_ascii=False)}\n\n".encode()
