"""Caller authentication and credential isolation for the LLM Gateway.

Upstream provider keys live only in gateway configuration. Callers present the
gateway's own API key via ``Authorization: Bearer <key>`` or ``X-API-Key``.
Keys are compared in constant time and usage records only keep a short SHA-256
fingerprint.
"""

from __future__ import annotations

import hashlib

from fastapi import Request

from .config import LLMGatewaySettings
from .utils import LLMGatewayError, constant_time_equals


def extract_api_key(request: Request) -> str | None:
    authorization = request.headers.get("authorization")
    if authorization and authorization.lower().startswith("bearer "):
        key = authorization[7:].strip()
        if key:
            return key
    api_key = request.headers.get("x-api-key")
    if api_key:
        return api_key.strip() or None
    return None


def llm_key_fingerprint(value: str | None) -> str:
    if not value:
        return "anonymous"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def verify_gateway_key(supplied: str | None, configured: list[str]) -> bool:
    if not supplied:
        return False
    matched = False
    for candidate in configured:
        if constant_time_equals(supplied, candidate):
            matched = True
    return matched


def resolve_caller_identity(request: Request, settings: LLMGatewaySettings) -> str:
    """Validate the caller key and return a non-reversible identity fingerprint."""
    supplied = extract_api_key(request)
    configured = [key for key in settings.api_keys if key]
    if configured:
        if not verify_gateway_key(supplied, configured):
            raise LLMGatewayError(
                "Invalid or missing API key",
                status_code=401,
                error_type="authentication_error",
                code="invalid_api_key",
            )
        return llm_key_fingerprint(supplied)
    client_host = request.client.host if request.client else "anonymous"
    return llm_key_fingerprint(supplied or client_host)
