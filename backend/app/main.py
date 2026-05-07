"""FastAPI application entry point for emotion-aware LLM orchestration platform."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application lifecycle.

    Startup: configure application lifecycle hooks.
    Shutdown: clean up resources.
    """
    logger.info("Application startup")
    yield
    logger.info("Application shutdown")


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    settings = get_settings()

    # Configure logging
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    app = FastAPI(
        title="Emotion-Aware LLM Orchestration Platform",
        description="Production-style conversational AI with emotion detection and adaptive routing",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Configure CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure appropriately for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Health check endpoint
    @app.get("/health")
    def health_check() -> dict:
        """Health check endpoint."""
        return {"status": "ok"}

    # Include all API routers
    from app.routers import analyze, chat, conversation, metrics

    app.include_router(analyze.router)
    app.include_router(chat.router)
    app.include_router(conversation.router)
    app.include_router(metrics.router)

    return app


app = create_app()
