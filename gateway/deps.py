"""FastAPI dependency helpers resolving caller identity."""

from __future__ import annotations

from fastapi import Request

from .auth import resolve_caller_identity


async def llm_identity(request: Request) -> str:
    """Authenticate caller via gateway API key, then apply token-bucket limiting."""
    settings = request.app.state.config.llm_gateway
    identity = resolve_caller_identity(request, settings)
    limiter = request.app.state.llm_rate_limiter
    await limiter.check(identity)
    request.state.llm_identity = identity
    return identity
