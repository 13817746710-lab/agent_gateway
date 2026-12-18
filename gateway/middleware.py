"""ASGI middlewares for the LLM Gateway: trace id, CORS helpers and error shielding."""

from __future__ import annotations

import contextvars
import os
import uuid
from typing import Any

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse

TRACE_ID_HEADER = "X-Trace-Id"
CORS_EXPOSED_HEADERS = (TRACE_ID_HEADER, "X-Request-ID")

_trace_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("gateway_trace_id", default=None)


def generate_trace_id() -> str:
    return uuid.uuid4().hex


def normalize_trace_id(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > 128 or any(ch in cleaned for ch in "\r\n"):
        return None
    return cleaned


def get_configured_cors_origins() -> list[str]:
    raw = os.environ.get("GATEWAY_CORS_ORIGINS", "")
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


class TraceMiddleware:
    """Bind a trace id to the request context and echo it in responses."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        trace_id = normalize_trace_id(headers.get(TRACE_ID_HEADER)) or generate_trace_id()
        token = _trace_id_var.set(trace_id)
        if scope["type"] == "http":
            scope.setdefault("state", {})["trace_id"] = trace_id
        started = False

        async def send_wrapper(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                mutable = MutableHeaders(scope=message)
                mutable[TRACE_ID_HEADER] = trace_id
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            if not started and scope["type"] == "http":
                path = str(scope.get("path") or "")
                if path.startswith("/v1/") or path.startswith("/admin/") or path in ("/v1", "/admin"):
                    content: dict[str, Any] = {
                        "error": {
                            "message": "Internal server error",
                            "type": "gateway_error",
                            "param": None,
                            "code": "internal_error",
                            "details": {"trace_id": trace_id},
                        }
                    }
                else:
                    content = {"detail": "Internal Server Error", "trace_id": trace_id}
                response = JSONResponse(
                    status_code=500,
                    content=content,
                    headers={TRACE_ID_HEADER: trace_id},
                )
                await response(scope, receive, send)
            else:
                raise
        finally:
            try:
                _trace_id_var.reset(token)
            except ValueError:
                pass
