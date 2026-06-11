"""GeoREE AI — /api/v1/health"""

from fastapi import APIRouter
from services.model_service import model_service

router = APIRouter()


@router.get("/health")
async def health():
    loaded = model_service._bundle is not None
    return {
        "status": "ok" if loaded else "warming_up",
        "model_loaded": loaded,
        "service": "GeoREE AI API v2.0",
    }
