"""Upstream model-provider runtime (HTTP transport for OpenAI-compatible APIs).

This module owns the actual network boundary to model providers: it injects
provider credentials at egress, enforces per-provider concurrency limits, keeps
per-provider timeouts, opens streaming connections and normalises upstream HTTP
failures into ``LLMUpstreamError``.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from .config import LLMGatewaySettings, LLMProviderSettings
from .runtime import LLMProviderConcurrencyLimiter
from .utils import LLMUpstreamError


class _ManagedStreamResponse:
    """Releases the provider concurrency slot when the streamed response closes."""

    def __init__(self, response: httpx.Response, provider: str, limiter: LLMProviderConcurrencyLimiter) -> None:
        self._response = response
        self._limiter = limiter
        self._provider = provider
        self._released = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._response, name)

    async def aiter_bytes(self):
        async for chunk in self._response.aiter_bytes():
            yield chunk

    async def aclose(self) -> None:
        if not self._released:
            self._released = True
            self._limiter.release(self._provider)
        await self._response.aclose()


class LLMUpstreamClient:
    """OpenAI-compatible upstream HTTP client."""

    def __init__(
        self,
        settings: LLMGatewaySettings,
        client: httpx.AsyncClient | None = None,
        limiter: LLMProviderConcurrencyLimiter | None = None,
    ) -> None:
        self.settings = settings
        self.client = client or httpx.AsyncClient()
        self._owns_client = client is None
        self._limiter = limiter or LLMProviderConcurrencyLimiter(settings)

    async def close(self) -> None:
        if self._owns_client:
            await self.client.aclose()

    def _headers(self, provider: LLMProviderSettings, request_id: str) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "X-Request-ID": request_id,
            **provider.extra_headers,
        }
        if provider.api_key:
            headers["Authorization"] = f"Bearer {provider.api_key}"
        return headers

    def _timeout(self, provider: LLMProviderSettings) -> httpx.Timeout:
        return httpx.Timeout(
            timeout=provider.timeout_seconds,
            connect=provider.connect_timeout_seconds,
        )

    async def request_json(self, provider_name: str, path: str, body: dict[str, Any], request_id: str) -> dict[str, Any]:
        provider = self.settings.providers.get(provider_name)
        if provider is None:
            raise LLMUpstreamError(f"Unknown provider: {provider_name}", retryable=False)
        if not await self._limiter.try_acquire(provider_name):
            raise LLMUpstreamError(
                f"{provider_name}: provider concurrency limit reached",
                status_code=503,
                retryable=False,
            )
        try:
            url = f"{provider.base_url.rstrip('/')}{path}"
            try:
                response = await self.client.post(
                    url,
                    headers=self._headers(provider, request_id),
                    json=body,
                    timeout=self._timeout(provider),
                )
            except (httpx.TimeoutException, httpx.NetworkError, httpx.HTTPError) as exc:
                raise LLMUpstreamError(f"{provider_name}: {type(exc).__name__}", retryable=True) from exc
            if response.is_error:
                raise self._http_error(provider_name, response)
            try:
                return response.json()
            except (json.JSONDecodeError, ValueError) as exc:
                raise LLMUpstreamError(f"{provider_name}: upstream returned invalid JSON", retryable=True) from exc
        finally:
            self._limiter.release(provider_name)

    async def open_stream(
        self, provider_name: str, path: str, body: dict[str, Any], request_id: str
    ) -> _ManagedStreamResponse | httpx.Response:
        provider = self.settings.providers.get(provider_name)
        if provider is None:
            raise LLMUpstreamError(f"Unknown provider: {provider_name}", retryable=False)
        if not await self._limiter.try_acquire(provider_name):
            raise LLMUpstreamError(
                f"{provider_name}: provider concurrency limit reached",
                status_code=503,
                retryable=False,
            )
        try:
            url = f"{provider.base_url.rstrip('/')}{path}"
            request = self.client.build_request(
                "POST",
                url,
                headers={**self._headers(provider, request_id), "Accept": "text/event-stream"},
                json=body,
                timeout=self._timeout(provider),
            )
            try:
                response = await self.client.send(request, stream=True)
            except (httpx.TimeoutException, httpx.NetworkError, httpx.HTTPError) as exc:
                raise LLMUpstreamError(f"{provider_name}: {type(exc).__name__}", retryable=True) from exc
            if response.is_error:
                await response.aread()
                error = self._http_error(provider_name, response)
                await response.aclose()
                raise error
            return _ManagedStreamResponse(response, provider_name, self._limiter)
        except Exception:
            self._limiter.release(provider_name)
            raise

    def _http_error(self, provider_name: str, response: httpx.Response) -> LLMUpstreamError:
        retryable = response.status_code in self.settings.retry.retry_statuses
        message = f"{provider_name}: HTTP {response.status_code}"
        details: Any = None
        try:
            details = response.json()
            upstream_message = details.get("error", {}).get("message") if isinstance(details, dict) else None
            if upstream_message:
                message = f"{message}: {upstream_message}"
        except (json.JSONDecodeError, ValueError, AttributeError):
            details = response.text[:1000]
        status = response.status_code if 400 <= response.status_code < 500 else 502
        return LLMUpstreamError(message, status_code=status, retryable=retryable, details=details)
