"""FastAPI application factory for the standalone OpenAI-compatible LLM Gateway."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from .agent_runtime import LLMUpstreamClient
from .config import AppConfig, load_config
from .db import Database
from .middleware import CORS_EXPOSED_HEADERS, TraceMiddleware, get_configured_cors_origins
from .routers import (
    admin_router,
    health_router,
    invoke_router,
    models_router,
    prompts_router,
    streams_router,
)
from .runtime import LLMModelRouter, LLMProviderConcurrencyLimiter, LLMRateLimiter
from .services import (
    LLMGatewayService,
    LLMPromptRepository,
    LLMUsageRepository,
    llm_gateway_error_handler,
    llm_http_exception_handler,
    llm_validation_exception_handler,
)
from .utils import LLMGatewayError

logger = logging.getLogger("gateway")


def create_app(config: AppConfig | None = None, *, llm_http_client: Any = None) -> FastAPI:
    config = config or load_config()

    db = Database(config.database_path)
    db.init_schema()

    llm_settings = config.llm_gateway
    llm_prompts = LLMPromptRepository(db)
    llm_usage = LLMUsageRepository(db, llm_settings)
    llm_model_router = LLMModelRouter(llm_settings)
    llm_concurrency = LLMProviderConcurrencyLimiter(llm_settings)
    llm_upstream = LLMUpstreamClient(llm_settings, llm_http_client, limiter=llm_concurrency)
    llm_rate_limiter = LLMRateLimiter(llm_settings)
    llm_gateway = LLMGatewayService(llm_settings, llm_model_router, llm_upstream, llm_prompts, llm_usage)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info(
            "LLM gateway ready: service=%s data_dir=%s database=%s",
            llm_settings.service_name,
            config.runtime_root,
            config.database_path,
        )
        try:
            yield
        finally:
            await llm_upstream.close()
            await db.close()

    enable_docs = os.environ.get("GATEWAY_ENABLE_DOCS", "true").strip().lower() not in ("0", "false", "no", "off")
    app = FastAPI(
        title="LLM Gateway (Standalone)",
        description="OpenAI-compatible model access and governance gateway",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs" if enable_docs else None,
        redoc_url="/redoc" if enable_docs else None,
        openapi_url="/openapi.json" if enable_docs else None,
    )

    app.state.config = config
    app.state.db = db
    app.state.llm_prompts = llm_prompts
    app.state.llm_usage = llm_usage
    app.state.llm_model_router = llm_model_router
    app.state.llm_upstream = llm_upstream
    app.state.llm_rate_limiter = llm_rate_limiter
    app.state.llm_concurrency = llm_concurrency
    app.state.llm_gateway = llm_gateway

    app.add_exception_handler(LLMGatewayError, llm_gateway_error_handler)
    app.add_exception_handler(RequestValidationError, llm_validation_exception_handler)
    app.add_exception_handler(StarletteHTTPException, llm_http_exception_handler)

    # Middleware registration order: inner-most first, outer-most last.
    cors_origins = get_configured_cors_origins()
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=list(CORS_EXPOSED_HEADERS),
        )
    app.add_middleware(TraceMiddleware)

    for router in (
        health_router,
        models_router,
        invoke_router,
        prompts_router,
        admin_router,
        streams_router,
    ):
        app.include_router(router)

    return app
