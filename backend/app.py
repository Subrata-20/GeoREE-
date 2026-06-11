"""
GeoREE AI — FastAPI Backend
Rare Earth Element Prospectivity Prediction API
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging

from routes.predict import router as predict_router
from routes.batch_predict import router as batch_router
from routes.health import router as health_router
from services.model_service import model_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("GeoREE AI backend starting up…")
    model_service.load_or_train()
    logger.info("Model ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="GeoREE AI API",
    description="Rare Earth Element Prospectivity Prediction — ML + XAI Backend",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # restrict to your Vercel domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router, prefix="/api/v1", tags=["Health"])
app.include_router(predict_router, prefix="/api/v1", tags=["Prediction"])
app.include_router(batch_router, prefix="/api/v1", tags=["Batch"])


@app.get("/")
async def root():
    return {"service": "GeoREE AI API", "version": "2.0.0", "status": "operational"}
