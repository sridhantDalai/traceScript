from fastapi import APIRouter

from . import analysis, health

api_router = APIRouter(prefix="/api")
api_router.include_router(health.router)
api_router.include_router(analysis.router)
