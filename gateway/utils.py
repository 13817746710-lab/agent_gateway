"""Shared utility helpers and unified gateway error types."""

from __future__ import annotations

import hmac
from datetime import UTC, datetime
from typing import Any


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def constant_time_equals(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


class LLMGatewayError(Exception):
    """Unified OpenAI-style error raised anywhere in the gateway stack."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 500,
        error_type: str = "gateway_error",
        code: str | None = None,
        param: str | None = None,
        details: Any = None,
        retry_after: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type
        self.code = code
        self.param = param
        self.details = details
        self.retry_after = retry_after


class LLMUpstreamError(LLMGatewayError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        retryable: bool = False,
        details: Any = None,
    ) -> None:
        super().__init__(message, status_code=status_code, error_type="upstream_error", details=details)
        self.retryable = retryable


class LLMStructuredOutputError(LLMGatewayError):
    def __init__(self, message: str, *, details: Any = None) -> None:
        super().__init__(
            message,
            status_code=422,
            error_type="structured_output_error",
            code="invalid_model_output",
            details=details,
        )


def llm_error_payload(error: LLMGatewayError) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "error": {
            "message": error.message,
            "type": error.error_type,
            "param": error.param,
            "code": error.code,
        }
    }
    if error.details is not None:
        payload["error"]["details"] = error.details
    return payload
