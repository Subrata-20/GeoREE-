"""
GeoREE AI — /api/v1/batch-predict
CSV batch upload and prediction endpoint.
"""

import io
import csv
import json
import logging
from fastapi import APIRouter, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
import pandas as pd

from services.model_service import model_service, NUMERIC_COLS, CATEGORICAL_COLS

logger = logging.getLogger(__name__)
router = APIRouter()

ALL_INPUT_COLS = CATEGORICAL_COLS + [
    c for c in NUMERIC_COLS
    if c not in (
        "lithology_prior", "structure_prior", "geophys_prior",
        "alteration_prior", "weathering_prior", "placer_prior", "prior_score",
    )
]


@router.post("/batch-predict")
async def batch_predict(file: UploadFile = File(...)):
    """
    Upload a CSV file with geological feature columns.
    Returns predictions for every row.
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are accepted.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {e}")

    # Fill missing columns with sensible defaults so partial CSVs still work
    defaults = {
        "rock_type": "other", "tectonic_setting": "unknown",
        "soil_type": "unknown", "climate_class": "unknown", "drainage_pattern": "unknown",
        "elevation_m": 400.0, "slope_deg": 5.0, "terrain_roughness": 0.4,
        "fault_distance_km": 10.0, "fault_density": 2.0, "lineament_density": 0.4,
        "magnetic_anomaly": 50.0, "radiometric_anomaly": 45.0,
        "th_ppm": 25.0, "u_ppm": 8.0, "k_pct": 2.5,
        "iron_oxide_index": 0.4, "silica_clay_index": 0.4,
        "circularity_index": 0.4, "radial_drainage_score": 0.4,
        "rainfall_mm": 1200.0, "temperature_c": 22.0, "weathering_intensity": 0.4,
        "heavy_mineral_sand_score": 0.3, "clay_rich_score": 0.4,
        "distance_to_coast_km": 100.0,
    }
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val

    if len(df) > 5000:
        raise HTTPException(status_code=400, detail="Maximum 5,000 rows per batch request.")

    try:
        result_df = model_service.predict_batch(df)
    except Exception as e:
        logger.exception("Batch prediction error")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

    output_cols = (
        [c for c in df.columns if c in ALL_INPUT_COLS]
        + ["probability", "score_pct", "prediction", "category", "confidence_pct", "prior_score"]
    )
    out = result_df[[c for c in output_cols if c in result_df.columns]]

    # Summary stats
    total = len(out)
    high = int((out["category"] == "High").sum())
    moderate = int((out["category"] == "Moderate").sum())
    low = int((out["category"] == "Low").sum())
    avg_prob = float(out["probability"].mean())

    rows = out.to_dict(orient="records")

    return {
        "total_rows": total,
        "summary": {
            "high_potential": high,
            "moderate_potential": moderate,
            "low_potential": low,
            "average_probability": round(avg_prob, 4),
        },
        "results": rows,
        "columns": list(out.columns),
    }


@router.post("/batch-predict/download")
async def batch_predict_download(file: UploadFile = File(...)):
    """
    Same as batch-predict but returns the result as a downloadable CSV.
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are accepted.")
    contents = await file.read()
    df = pd.read_csv(io.BytesIO(contents))

    defaults = {
        "rock_type": "other", "tectonic_setting": "unknown",
        "soil_type": "unknown", "climate_class": "unknown", "drainage_pattern": "unknown",
        "elevation_m": 400.0, "slope_deg": 5.0, "terrain_roughness": 0.4,
        "fault_distance_km": 10.0, "fault_density": 2.0, "lineament_density": 0.4,
        "magnetic_anomaly": 50.0, "radiometric_anomaly": 45.0,
        "th_ppm": 25.0, "u_ppm": 8.0, "k_pct": 2.5,
        "iron_oxide_index": 0.4, "silica_clay_index": 0.4,
        "circularity_index": 0.4, "radial_drainage_score": 0.4,
        "rainfall_mm": 1200.0, "temperature_c": 22.0, "weathering_intensity": 0.4,
        "heavy_mineral_sand_score": 0.3, "clay_rich_score": 0.4,
        "distance_to_coast_km": 100.0,
    }
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val

    result_df = model_service.predict_batch(df)
    output_cols = (
        [c for c in df.columns if c in ALL_INPUT_COLS]
        + ["probability", "score_pct", "prediction", "category", "confidence_pct", "prior_score"]
    )
    out = result_df[[c for c in output_cols if c in result_df.columns]]

    stream = io.StringIO()
    out.to_csv(stream, index=False)
    stream.seek(0)

    return StreamingResponse(
        iter([stream.read()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=georee_predictions.csv"},
    )


@router.get("/batch-predict/template")
async def download_template():
    """Returns a CSV template with the correct column headers."""
    header = ",".join(ALL_INPUT_COLS)
    example = ",".join([
        "carbonatite", "rift", "lateritic", "tropical", "circular",
        "220", "7", "0.55", "1.5", "5.2", "0.88",
        "92", "88", "75", "18", "5.5",
        "0.81", "0.76", "0.92", "0.86",
        "1900", "27", "0.74", "0.30", "0.82", "85", "0.88",
    ])
    csv_content = f"{header}\n{example}\n"

    return StreamingResponse(
        iter([csv_content]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=georee_template.csv"},
    )
