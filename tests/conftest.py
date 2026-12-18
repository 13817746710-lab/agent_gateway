"""Shared fixtures for the standalone LLM Gateway pytest suite (httpx ASGI transport)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import httpx

from gateway.config import AppConfig, load_config
from gateway.main import create_app

ROOT = Path(__file__).resolve().parent.parent


def make_config(db_path: str | Path, **overrides: Any) -> AppConfig:
    """Build an isolated gateway config whose SQLite DB lives at ``db_path``."""
    config = load_config(ROOT / "config.example.yaml")
    path = Path(db_path)
    config.data_dir = str(path.parent)
    if "llm_gateway" in overrides:
        config.llm_gateway = overrides.pop("llm_gateway")
    if overrides:
        raise TypeError(f"Unsupported make_config overrides: {sorted(overrides)}")
    return config


@asynccontextmanager
async def gateway_client(
    config: AppConfig,
    *,
    llm_http_client: Any = None,
) -> AsyncIterator[httpx.AsyncClient]:
    """Run the gateway app in-process with httpx, including its lifespan hooks.

    ``llm_http_client`` injects an httpx client (for example MockTransport) for
    the upstream provider calls.
    """
    app = create_app(config, llm_http_client=llm_http_client)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
            timeout=30.0,
            trust_env=False,
        ) as client:
            yield client
