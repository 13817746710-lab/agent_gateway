"""In-memory model routing and runtime governance (rate limiters, circuits).

The specification calls for a lightweight single-process implementation: token
bucket rate limiting per caller identity, model alias resolution with priority
or weighted round-robin, and a per-provider circuit breaker with cooldown.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any

from .config import LLMGatewaySettings, LLMRouteSettings
from .utils import LLMGatewayError


@dataclass
class _LLMBucket:
    tokens: float
    updated_at: float


class LLMRateLimiter:
    """Process-local token bucket per caller identity."""

    def __init__(self, settings: LLMGatewaySettings) -> None:
        self.settings = settings
        self._buckets: dict[str, _LLMBucket] = {}
        self._lock = asyncio.Lock()

    async def check(self, identity: str) -> None:
        rate = self.settings.rate_limit
        if not rate.enabled:
            return
        now = time.monotonic()
        refill_per_second = rate.requests_per_minute / 60.0
        capacity = float(rate.burst)
        async with self._lock:
            bucket = self._buckets.setdefault(identity, _LLMBucket(capacity, now))
            bucket.tokens = min(capacity, bucket.tokens + (now - bucket.updated_at) * refill_per_second)
            bucket.updated_at = now
            if bucket.tokens < 1:
                retry_after = max(1, int((1 - bucket.tokens) / refill_per_second)) if refill_per_second > 0 else 60
                raise LLMGatewayError(
                    f"Rate limit exceeded. Retry in {retry_after}s",
                    status_code=429,
                    error_type="rate_limit_error",
                    code="rate_limit_exceeded",
                    retry_after=retry_after,
                )
            bucket.tokens -= 1


class LLMProviderConcurrencyLimiter:
    """Per-provider cap on concurrent in-flight upstream requests.

    ``try_acquire`` never blocks: when the provider slots are exhausted the
    route is treated as busy (``503`` upstream error) so the gateway can fall
    back to the next candidate.  Streaming connections hold their slot until
    the response is closed.
    """

    def __init__(self, settings: LLMGatewaySettings) -> None:
        self.settings = settings
        self._semaphores: dict[str, asyncio.Semaphore] = {}

    def _max_for(self, provider: str) -> int:
        provider_settings = self.settings.providers.get(provider)
        limit = self.settings.concurrency.max_per_provider
        if provider_settings is not None and provider_settings.max_concurrency is not None:
            limit = provider_settings.max_concurrency
        return max(0, int(limit))

    async def try_acquire(self, provider: str) -> bool:
        semaphore = self._semaphores.get(provider)
        if semaphore is None:
            limit = self._max_for(provider)
            if limit <= 0:
                return True
            semaphore = asyncio.Semaphore(limit)
            self._semaphores[provider] = semaphore
        if semaphore.locked():
            return False
        await semaphore.acquire()
        return True

    def release(self, provider: str) -> None:
        semaphore = self._semaphores.get(provider)
        if semaphore is not None and semaphore.locked():
            semaphore.release()


@dataclass
class _LLMCircuitState:
    failures: int = 0
    opened_at: float | None = None


class LLMModelRouter:
    """Model alias resolution, priority / weighted routing and circuit breaking."""

    def __init__(self, settings: LLMGatewaySettings) -> None:
        self.settings = settings
        self._circuits: dict[str, _LLMCircuitState] = {}
        self._counters: dict[str, int] = {}

    def candidates(self, model: str, api: str) -> list[LLMRouteSettings]:
        route_config = self.settings.models.get(model)
        if route_config is None:
            raise LLMGatewayError(
                f"Unknown model alias: {model}",
                status_code=404,
                error_type="invalid_request_error",
                code="model_not_found",
                param="model",
            )
        available: list[LLMRouteSettings] = []
        for route in route_config.routes:
            provider = self.settings.providers.get(route.provider)
            if provider is None or not provider.enabled:
                continue
            if route.api not in (api, "both"):
                continue
            if not self._is_available(route.provider):
                continue
            available.append(route)
        if not available:
            raise LLMGatewayError(
                f"No healthy route supports {api!r} for model {model!r}",
                status_code=503,
                error_type="service_unavailable_error",
                code="no_healthy_route",
            )
        if route_config.strategy == "priority":
            return available
        weighted = [route for route in available for _ in range(max(1, int(route.weight)))]
        offset = self._counters.get(model, 0) % len(weighted)
        self._counters[model] = self._counters.get(model, 0) + 1
        primary = weighted[offset]
        return [primary, *[route for route in available if route != primary]]

    def record_success(self, provider: str) -> None:
        self._circuits[provider] = _LLMCircuitState()

    def record_failure(self, provider: str) -> None:
        state = self._circuits.setdefault(provider, _LLMCircuitState())
        state.failures += 1
        if state.failures >= self.settings.circuit_breaker.failure_threshold:
            state.opened_at = time.monotonic()

    def _is_available(self, provider: str) -> bool:
        state = self._circuits.get(provider)
        if not state or state.opened_at is None:
            return True
        if time.monotonic() - state.opened_at >= self.settings.circuit_breaker.cooldown_seconds:
            state.failures = 0
            state.opened_at = None
            return True
        return False

    def status(self) -> dict[str, dict[str, Any]]:
        return {
            provider: {
                "failures": state.failures,
                "open": state.opened_at is not None and not self._is_available(provider),
            }
            for provider, state in self._circuits.items()
        }
