# GeoREE AI — Phase 2: Full-Stack ML Platform

> AI-Powered Rare Earth Element Prospectivity Mapping  
> Research by Tapasya Bhattacharjee · NIT Silchar · June 2026

---

## Architecture

```
georee-ai-phase2/
├── frontend/          ← React + Vite (deploy to Vercel)
│   ├── src/
│   │   ├── App.jsx          ← Full platform UI
│   │   ├── api/predict.js   ← API client layer
│   │   └── index.css
│   ├── package.json
│   ├── vite.config.js       ← Dev proxy → localhost:8000
│   └── .env.example
│
└── backend/           ← FastAPI + Uvicorn (deploy to Render)
    ├── app.py               ← FastAPI entry point
    ├── routes/
    │   ├── predict.py       ← POST /predict, GET /feature-options
    │   ├── batch_predict.py ← POST /batch-predict, GET /template
    │   └── health.py        ← GET /health
    ├── services/
    │   └── model_service.py ← Full ML pipeline (RF + LogReg ensemble)
    ├── model/               ← Auto-created: ree_model_bundle.pkl
    ├── requirements.txt
    └── render.yaml
```

---

## Quick Start (Local Dev)

### 1. Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt

uvicorn app:app --reload --port 8000
# Swagger UI: http://localhost:8000/docs
```

On first start, the model trains on synthetic data (~10s) and saves to `model/ree_model_bundle.pkl`. Subsequent starts load instantly.

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
# → http://localhost:5173
```

The Vite dev proxy forwards `/api` → `localhost:8000` automatically. No `.env` needed for local dev.

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/v1/health` | Service status |
| `POST` | `/api/v1/predict` | Single-location REE prediction |
| `GET` | `/api/v1/feature-options` | Categorical dropdown values |
| `POST` | `/api/v1/batch-predict` | CSV batch prediction (JSON response) |
| `POST` | `/api/v1/batch-predict/download` | CSV batch prediction (CSV download) |
| `GET` | `/api/v1/batch-predict/template` | Download CSV column template |

---

## POST /api/v1/predict — Request Body

```json
{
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
  "heavy_mineral_sand_score": 0.30
}
```

### Response

```json
{
  "probability": 0.8734,
  "prediction": "High Potential",
  "category": "HIGH",
  "score": 84.1,
  "confidence": 92.3,
  "prior_score": 0.813,
  "prior_scores": {
    "lithology": 0.950,
    "structure": 0.824,
    "geophysics": 0.781,
    "alteration": 0.742,
    "weathering": 0.683,
    "placer": 0.441
  },
  "feature_importance": [...],
  "shap_values": [...],
  "top_positive_features": [...],
  "top_negative_features": [...],
  "model_probabilities": {
    "logistic": 0.812,
    "random_forest": 0.913,
    "ensemble": 0.877
  },
  "uncertainty": 0.051
}
```

---

## ML Model Architecture

The ensemble follows the notebook exactly (`tupi_intern_proj.ipynb`):

| Model | Weight | Notes |
|---|---|---|
| Logistic Regression | 35% | MaxEnt-like probabilistic baseline |
| Random Forest (400 trees) | 65% | Primary model, class-balanced |

The knowledge-driven prior scores (lithology, structure, geophysics, alteration, weathering, placer) are computed first and injected as features — exactly as in the notebook.

**Final prospectivity score** = 60% × ensemble probability + 40% × overall prior score

---

## Deployment

### Backend → Render

1. Push `backend/` to a GitHub repo
2. Create a new Render Web Service
3. Set **Build Command**: `pip install -r requirements.txt`
4. Set **Start Command**: `uvicorn app:app --host 0.0.0.0 --port $PORT`
5. Copy the service URL (e.g. `https://georee-ai-backend.onrender.com`)

### Frontend → Vercel

1. Push `frontend/` to GitHub
2. Import in Vercel
3. Add environment variable: `VITE_API_URL = https://georee-ai-backend.onrender.com/api/v1`
4. Deploy

---

## Connecting Real Training Data

Replace the synthetic dataset with real field data:

```python
# In services/model_service.py, replace _make_synthetic_dataset() call:
df = pd.read_csv("your_real_ree_dataset.csv")
df = compute_knowledge_priors(df)
# Ensure 'ree_presence' column exists (0 = absent, 1 = present)
```

Delete `model/ree_model_bundle.pkl` to force retraining on next startup.

---

## References

- Van Gosen et al. (2019) USGS Circular 1454  
- Woodruff et al. (2017) USGS Professional Paper 1802-O  
- Russo et al. (2025) Ion-adsorption clay deposits  
- Sun et al. (2024) Deep learning for mineral prospectivity  
- Mahboob et al. (2024) ML with satellite remote sensing  

*Research by Tapasya Bhattacharjee · NIT Silchar · June 2026*
