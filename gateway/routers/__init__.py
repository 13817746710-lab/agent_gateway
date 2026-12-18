"""API routers for the standalone LLM Gateway."""

from .auth import models_router
from .feedback import admin_router
from .misc import health_router, streams_router
from .runs import invoke_router
from .threads import prompts_router

__all__ = [
    "health_router",
    "models_router",
    "invoke_router",
    "prompts_router",
    "admin_router",
    "streams_router",
]
