"""Configuration for the standalone OpenAI-compatible LLM Gateway.

The gateway keeps the configuration focused on the nine responsibilities from
the specification: unified protocol entry, credential isolation, model alias
routing, reliability, streaming, structured output, prompt governance, usage
accounting and unified errors.  YAML values support ``${ENV:-default}``
expansion so upstream keys never need to live in the repository.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parent.parent

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        def replace(match: re.Match[str]) -> str:
            name, default = match.group(1), match.group(2)
            if name in os.environ:
                return os.environ[name]
            return default if default is not None else ""

        return _ENV_PATTERN.sub(replace, value)
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    return value


@dataclass
class ServerSettings:
    host: str = "127.0.0.1"
    port: int = 8010


@dataclass
class LLMRetrySettings:
    max_attempts_per_route: int = 2
    base_delay_seconds: float = 0.25
    max_delay_seconds: float = 4.0
    retry_statuses: set[int] = field(default_factory=lambda: {408, 409, 429, 500, 502, 503, 504})


@dataclass
class LLMCircuitBreakerSettings:
    failure_threshold: int = 5
    cooldown_seconds: float = 30.0


@dataclass
class LLMRateLimitSettings:
    enabled: bool = True
    requests_per_minute: int = 60
    burst: int = 10


@dataclass
class LLMStreamCheckpointSettings:
    enabled: bool = False
    flush_interval_seconds: float = 1.0
    max_chars: int = 200_000


@dataclass
class LLMConcurrencySettings:
    max_per_provider: int = 10


@dataclass
class LLMBudgetSettings:
    enabled: bool = False
    window_seconds: int = 86400
    max_cost_usd: float | None = None
    max_total_tokens: int | None = None


@dataclass
class LLMProviderSettings:
    name: str
    base_url: str
    api_key: str = ""
    enabled: bool = True
    timeout_seconds: float = 120.0
    connect_timeout_seconds: float = 10.0
    max_concurrency: int | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)


@dataclass
class LLMRouteSettings:
    provider: str
    model: str
    weight: int = 1
    api: str = "both"

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "weight": self.weight,
            "api": self.api,
        }


@dataclass
class LLMModelRouteSettings:
    strategy: str = "priority"
    routes: list[LLMRouteSettings] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"strategy": self.strategy, "routes": [route.to_dict() for route in self.routes]}


@dataclass
class LLMPricingSettings:
    input_per_million: float = 0.0
    output_per_million: float = 0.0
    cached_input_per_million: float | None = None


@dataclass
class LLMGatewaySettings:
    service_name: str = "deer-flow-llm-gateway"
    api_keys: list[str] = field(default_factory=list)
    structured_output_retries: int = 1
    retry: LLMRetrySettings = field(default_factory=LLMRetrySettings)
    circuit_breaker: LLMCircuitBreakerSettings = field(default_factory=LLMCircuitBreakerSettings)
    rate_limit: LLMRateLimitSettings = field(default_factory=LLMRateLimitSettings)
    stream_checkpoint: LLMStreamCheckpointSettings = field(default_factory=LLMStreamCheckpointSettings)
    concurrency: LLMConcurrencySettings = field(default_factory=LLMConcurrencySettings)
    budget: LLMBudgetSettings = field(default_factory=LLMBudgetSettings)
    providers: dict[str, LLMProviderSettings] = field(default_factory=dict)
    models: dict[str, LLMModelRouteSettings] = field(default_factory=dict)
    pricing: dict[str, LLMPricingSettings] = field(default_factory=dict)


@dataclass
class AppConfig:
    server: ServerSettings = field(default_factory=ServerSettings)
    data_dir: str = "./data"
    llm_gateway: LLMGatewaySettings = field(default_factory=LLMGatewaySettings)

    @property
    def runtime_root(self) -> Path:
        path = Path(self.data_dir).expanduser()
        if not path.is_absolute():
            path = (PACKAGE_ROOT / path).resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def database_path(self) -> Path:
        return self.runtime_root / "gateway.db"


def _default_config_path() -> Path | None:
    env_path = os.environ.get("GATEWAY_CODE_CONFIG")
    if env_path:
        return Path(env_path).expanduser()
    for candidate in (PACKAGE_ROOT / "config.yaml", PACKAGE_ROOT / "config.example.yaml"):
        if candidate.exists():
            return candidate
    return None


def load_config(path: str | Path | None = None) -> AppConfig:
    config = AppConfig()
    config_path = Path(path).expanduser() if path else _default_config_path()
    if config_path is not None and config_path.exists():
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if isinstance(raw, dict):
            server = raw.get("server") or {}
            if isinstance(server, dict):
                config.server.host = str(server.get("host", config.server.host))
                config.server.port = int(server.get("port", config.server.port))

            data_dir = raw.get("data_dir")
            if data_dir:
                config.data_dir = str(data_dir)

            llm_gateway = raw.get("llm_gateway")
            if isinstance(llm_gateway, dict):
                _apply_llm_gateway_settings(config.llm_gateway, llm_gateway)

    if os.environ.get("GATEWAY_CODE_HOST"):
        config.server.host = os.environ["GATEWAY_CODE_HOST"]
    if os.environ.get("GATEWAY_CODE_PORT"):
        config.server.port = int(os.environ["GATEWAY_CODE_PORT"])
    if os.environ.get("GATEWAY_CODE_DATA_DIR"):
        config.data_dir = os.environ["GATEWAY_CODE_DATA_DIR"]
    return config


def _apply_llm_gateway_settings(settings: LLMGatewaySettings, raw: dict[str, Any]) -> None:
    """Populate LLM gateway settings from a YAML section with env expansion."""
    data = _expand_env(raw)
    if not isinstance(data, dict):
        return
    if data.get("service_name"):
        settings.service_name = str(data["service_name"])
    api_keys = data.get("api_keys")
    if isinstance(api_keys, list):
        settings.api_keys = [str(key) for key in api_keys if str(key).strip()]
    if "structured_output_retries" in data:
        settings.structured_output_retries = max(0, int(data["structured_output_retries"] or 0))

    retry = data.get("retry")
    if isinstance(retry, dict):
        settings.retry.max_attempts_per_route = max(
            1, int(retry.get("max_attempts_per_route", settings.retry.max_attempts_per_route))
        )
        settings.retry.base_delay_seconds = max(
            0.0, float(retry.get("base_delay_seconds", settings.retry.base_delay_seconds))
        )
        settings.retry.max_delay_seconds = max(
            0.0, float(retry.get("max_delay_seconds", settings.retry.max_delay_seconds))
        )
        statuses = retry.get("retry_statuses")
        if isinstance(statuses, list):
            settings.retry.retry_statuses = {int(item) for item in statuses}

    breaker = data.get("circuit_breaker")
    if isinstance(breaker, dict):
        settings.circuit_breaker.failure_threshold = max(
            1, int(breaker.get("failure_threshold", settings.circuit_breaker.failure_threshold))
        )
        settings.circuit_breaker.cooldown_seconds = max(
            0.0, float(breaker.get("cooldown_seconds", settings.circuit_breaker.cooldown_seconds))
        )

    rate_limit = data.get("rate_limit")
    if isinstance(rate_limit, dict):
        settings.rate_limit.enabled = bool(rate_limit.get("enabled", settings.rate_limit.enabled))
        settings.rate_limit.requests_per_minute = max(
            1, int(rate_limit.get("requests_per_minute", settings.rate_limit.requests_per_minute))
        )
        settings.rate_limit.burst = max(1, int(rate_limit.get("burst", settings.rate_limit.burst)))

    checkpoint = data.get("stream_checkpoint")
    if isinstance(checkpoint, dict):
        settings.stream_checkpoint.enabled = bool(checkpoint.get("enabled", settings.stream_checkpoint.enabled))
        settings.stream_checkpoint.flush_interval_seconds = max(
            0.0,
            float(checkpoint.get("flush_interval_seconds", settings.stream_checkpoint.flush_interval_seconds)),
        )
        settings.stream_checkpoint.max_chars = max(
            1, int(checkpoint.get("max_chars", settings.stream_checkpoint.max_chars))
        )

    concurrency = data.get("concurrency")
    if isinstance(concurrency, dict):
        settings.concurrency.max_per_provider = max(
            0, int(concurrency.get("max_per_provider", settings.concurrency.max_per_provider))
        )

    budget = data.get("budget")
    if isinstance(budget, dict):
        settings.budget.enabled = bool(budget.get("enabled", settings.budget.enabled))
        settings.budget.window_seconds = max(1, int(budget.get("window_seconds", settings.budget.window_seconds)))
        if budget.get("max_cost_usd") is not None:
            settings.budget.max_cost_usd = float(budget["max_cost_usd"])
        if budget.get("max_total_tokens") is not None:
            settings.budget.max_total_tokens = max(1, int(budget["max_total_tokens"]))

    providers = data.get("providers")
    if isinstance(providers, dict):
        settings.providers = {}
        for name, item in providers.items():
            if not isinstance(item, dict):
                continue
            base_url = str(item.get("base_url") or "")
            if not base_url:
                continue
            settings.providers[str(name)] = LLMProviderSettings(
                name=str(name),
                base_url=base_url.rstrip("/"),
                api_key=str(item.get("api_key") or ""),
                enabled=bool(item.get("enabled", True)),
                timeout_seconds=float(item.get("timeout_seconds", 120.0)),
                connect_timeout_seconds=float(item.get("connect_timeout_seconds", 10.0)),
                max_concurrency=int(item["max_concurrency"]) if item.get("max_concurrency") is not None else None,
                extra_headers={str(k): str(v) for k, v in (item.get("extra_headers") or {}).items()},
            )

    models = data.get("models")
    if isinstance(models, dict):
        settings.models = {}
        for alias, item in models.items():
            if not isinstance(item, dict):
                continue
            routes: list[LLMRouteSettings] = []
            for route in item.get("routes") or []:
                if not isinstance(route, dict) or not route.get("provider") or not route.get("model"):
                    continue
                api_value = str(route.get("api") or "both")
                if api_value not in ("chat", "responses", "both"):
                    api_value = "both"
                routes.append(
                    LLMRouteSettings(
                        provider=str(route["provider"]),
                        model=str(route["model"]),
                        weight=max(1, int(route.get("weight") or 1)),
                        api=api_value,
                    )
                )
            if routes:
                strategy = str(item.get("strategy") or "priority")
                if strategy not in ("priority", "weighted_round_robin"):
                    strategy = "priority"
                settings.models[str(alias)] = LLMModelRouteSettings(strategy=strategy, routes=routes)

    pricing = data.get("pricing")
    if isinstance(pricing, dict):
        settings.pricing = {}
        for model_name, item in pricing.items():
            if not isinstance(item, dict):
                continue
            cached = item.get("cached_input_per_million")
            settings.pricing[str(model_name)] = LLMPricingSettings(
                input_per_million=float(item.get("input_per_million") or 0),
                output_per_million=float(item.get("output_per_million") or 0),
                cached_input_per_million=float(cached) if cached is not None else None,
            )
