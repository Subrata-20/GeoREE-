"""
GeoREE AI — /api/v1/predict
Single-location REE prospectivity prediction.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any
import logging

from services.model_service import model_service

logger = logging.getLogger(__name__)
router = APIRouter()


# ─── Input schema ─────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    # Categorical
    rock_type: str = Field("carbonatite", description="Host rock lithology type")
    tectonic_setting: str = Field("rift", description="Regional tectonic context")
    soil_type: str = Field("clay_rich", description="Surface soil / regolith type")
    climate_class: str = Field("tropical", description="Köppen climate classification")
    drainage_pattern: str = Field("radial", description="Watershed drainage geometry")

    # Terrain
    elevation_m: float = Field(220.0, ge=0, le=5000, description="Elevation above sea level (m)")
    slope_deg: float = Field(7.0, ge=0, le=90, description="Surface slope (degrees)")
    terrain_roughness: float = Field(0.55, ge=0, le=1, description="Terrain roughness index")

    # Structural
    fault_distance_km: float = Field(1.5, ge=0, le=200, description="Distance to nearest fault (km)")
    fault_density: float = Field(5.2, ge=0, le=20, description="Fault density (faults/100km²)")
    lineament_density: float = Field(0.88, ge=0, le=1, description="Structural lineament density")
    circularity_index: float = Field(0.92, ge=0, le=1, description="Ring-complex circularity score")
    radial_drainage_score: float = Field(0.86, ge=0, le=1, description="Radial drainage intensity")

    # Geophysical
    magnetic_anomaly: float = Field(92.0, ge=0, le=200, description="Aeromagnetic anomaly (nT)")
    radiometric_anomaly: float = Field(88.0, ge=0, le=200, description="Gamma-ray spectrometry anomaly")
    th_ppm: float = Field(75.0, ge=0, le=500, description="Thorium concentration (ppm)")
    u_ppm: float = Field(18.0, ge=0, le=200, description="Uranium concentration (ppm)")
    k_pct: float = Field(5.5, ge=0, le=15, description="Potassium (wt%)")

    # Environmental
    rainfall_mm: float = Field(1900.0, ge=0, le=10000, description="Annual rainfall (mm)")
    temperature_c: float = Field(27.0, ge=-30, le=60, description="Mean annual temperature (°C)")
    weathering_intensity: float = Field(0.74, ge=0, le=1, description="Chemical weathering intensity")
    distance_to_coast_km: float = Field(85.0, ge=0, le=2000, description="Distance to nearest coastline (km)")

    # Surface alteration
    iron_oxide_index: float = Field(0.81, ge=0, le=1, description="Iron-oxide spectral index")
    silica_clay_index: float = Field(0.76, ge=0, le=1, description="Silica-clay alteration index")
    clay_rich_score: float = Field(0.82, ge=0, le=1, description="Clay-rich zone score")
    heavy_mineral_sand_score: float = Field(0.30, ge=0, le=1, description="Heavy mineral sand score")

    class Config:
        json_schema_extra = {
            "example": {
                "rock_type": "carbonatite",
                "tectonic_setting": "rift",
                "soil_type": "lateritic",
                "climate_class": "tropical",
                "drainage_pattern": "circular",
                "elevation_m": 220,
                "slope_deg": 7,
                "terrain_roughness": 0.55,
                "fault_distance_km": 1.5,
                "fault_density": 5.2,
                "lineament_density": 0.88,
                "circularity_index": 0.92,
                "radial_drainage_score": 0.86,
                "magnetic_anomaly": 92,
                "radiometric_anomaly": 88,
                "th_ppm": 75,
                "u_ppm": 18,
                "k_pct": 5.5,
                "rainfall_mm": 1900,
                "temperature_c": 27,
                "weathering_intensity": 0.74,
                "distance_to_coast_km": 85,
                "iron_oxide_index": 0.81,
                "silica_clay_index": 0.76,
                "clay_rich_score": 0.82,
                "heavy_mineral_sand_score": 0.30,
            }
        }


# ─── Output schema ─────────────────────────────────────────────────────────────

class FeatureValue(BaseModel):
    feature: str
    importance: float
    shap: Optional[float] = None


class PredictResponse(BaseModel):
    probability: float
    prediction: str
    category: str
    score: float
    confidence: float
    prior_score: float
    prior_scores: Dict[str, float]
    feature_importance: List[FeatureValue]
    shap_values: List[FeatureValue]
    top_positive_features: List[FeatureValue]
    top_negative_features: List[FeatureValue]
    model_probabilities: Dict[str, float]
    uncertainty: float


# ─── Endpoint ─────────────────────────────────────────────────────────────────

@router.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """
    Run REE prospectivity prediction for a single geological location.
    Returns probability, SHAP values, prior scores, and feature importances.
    """
    try:
        location = request.model_dump()
        result = model_service.predict_single(location)

        # Convert list of dicts to list of FeatureValue
        result["feature_importance"] = [
            FeatureValue(**{k: v for k, v in f.items() if k in ("feature", "importance", "shap")})
            for f in result["feature_importance"]
        ]
        result["shap_values"] = [
            FeatureValue(**{k: v for k, v in s.items() if k in ("feature", "importance", "shap")})
            for s in result["shap_values"]
        ]
        result["top_positive_features"] = [
            FeatureValue(**{k: v for k, v in s.items() if k in ("feature", "importance", "shap")})
            for s in result["top_positive_features"]
        ]
        result["top_negative_features"] = [
            FeatureValue(**{k: v for k, v in s.items() if k in ("feature", "importance", "shap")})
            for s in result["top_negative_features"]
        ]

        return PredictResponse(**result)

    except Exception as e:
        logger.exception("Prediction error")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@router.get("/feature-options")
async def get_feature_options():
    """Returns all valid categorical dropdown options."""
    return {
        "rock_type": [
            "carbonatite", "alkaline_igneous", "peralkaline", "pegmatite_nyf",
            "pegmatite_lct", "granite", "syenite", "basalt", "metamorphic",
            "sedimentary", "alluvial", "coastal_sand", "weathered_regolith", "other",
        ],
        "tectonic_setting": [
            "rift", "craton_margin", "shield", "arc", "hotspot",
            "stable_platform", "passive_margin", "unknown",
        ],
        "soil_type": [
            "clay_rich", "lateritic", "sandy", "alluvial",
            "loamy", "rocky", "black_soil", "unknown",
        ],
        "climate_class": [
            "tropical", "subtropical", "temperate", "arid", "semi_arid", "cold", "unknown",
        ],
        "drainage_pattern": [
            "radial", "circular", "disrupted", "dendritic", "parallel", "trellis", "unknown",
        ],
    }
