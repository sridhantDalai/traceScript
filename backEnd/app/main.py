"""FastAPI application entry point.

    .venv/Scripts/python -m uvicorn app.main:app --port 8000
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import __version__
from .api.routes import api_router
from .config import get_settings
from .services.job_manager import get_job_manager

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    jm = get_job_manager()
    removed = jm.cleanup_expired()
    if removed:
        logging.getLogger(__name__).info("removed %d expired analyses", removed)
    yield
    jm.shutdown()


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(
        title="Invisible Handwriting Recognition API",
        version=__version__,
        description="Pen-trajectory extraction from video and trajectory-based handwriting recognition. "
                    "No pixels of the paper/ink are used as recognition input.",
        lifespan=lifespan,
    )
    app.add_middleware(CORSMiddleware, allow_origins=s.cors_origins, allow_origin_regex=s.cors_origin_regex,
                       allow_methods=["*"], allow_headers=["*"])
    app.include_router(api_router)
    return app


app = create_app()
