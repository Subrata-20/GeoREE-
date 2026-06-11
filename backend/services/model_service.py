"""
GeoREE AI — Model Service
Trains / loads the ensemble REE prospectivity model and exposes inference.
Logic extracted directly from tupi_intern_proj.ipynb.
"""

from __future__ import annotations

import logging
import math
import os
import pickle
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# ─── Feature definitions (from notebook) ──────────────────────────────────────
CATEGORICAL_COLS = [
    "rock_type", "tectonic_setting", "soil_type", "climate_class", "drainage_pattern",
]

NUMERIC_COLS = [
    "elevation_m", "slope_deg", "terrain_roughness",
    "fault_distance_km", "fault_density",
    "magnetic_anomaly", "radiometric_anomaly",
    "th_ppm", "u_ppm", "k_pct",
    "iron_oxide_index", "silica_clay_index", "circularity_index", "radial_drainage_score",
    "rainfall_mm", "temperature_c", "weathering_intensity",
    "heavy_mineral_sand_score", "clay_rich_score",
    "distance_to_coast_km", "lineament_density",
    # knowledge-driven priors injected before training
    "lithology_prior", "structure_prior", "geophys_prior",
    "alteration_prior", "weathering_prior", "placer_prior", "prior_score",
]

TARGET_COL = "ree_presence"
RANDOM_STATE = 42
MODEL_BUNDLE_PATH = Path(__file__).parent.parent / "model" / "ree_model_bundle.pkl"


# ─── Knowledge-driven priors (from notebook) ──────────────────────────────────

def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, x)))


ROCK_SCORES: Dict[str, float] = {
    "carbonatite": 1.00, "alkaline_igneous": 0.95, "peralkaline": 0.90,
    "pegmatite_nyf": 0.80, "pegmatite_lct": 0.45, "granite": 0.35,
    "syenite": 0.70, "basalt": 0.25, "metamorphic": 0.30,
    "sedimentary": 0.20, "alluvial": 0.50, "coastal_sand": 0.60,
    "weathered_regolith": 0.75, "other": 0.40,
}
TECTONIC_SCORES: Dict[str, float] = {
    "rift": 0.95, "craton_margin": 0.80, "shield": 0.75, "arc": 0.45,
    "hotspot": 0.70, "stable_platform": 0.35, "passive_margin": 0.55, "unknown": 0.40,
}
SOIL_SCORES: Dict[str, float] = {
    "clay_rich": 0.90, "lateritic": 0.85, "sandy": 0.55, "alluvial": 0.60,
    "loamy": 0.45, "rocky": 0.35, "black_soil": 0.40, "unknown": 0.40,
}
CLIMATE_SCORES: Dict[str, float] = {
    "tropical": 0.85, "subtropical": 0.80, "temperate": 0.50,
    "arid": 0.45, "semi_arid": 0.55, "cold": 0.35, "unknown": 0.45,
}
DRAINAGE_SCORES: Dict[str, float] = {
    "radial": 0.90, "circular": 0.85, "disrupted": 0.75,
    "dendritic": 0.40, "parallel": 0.35, "trellis": 0.55, "unknown": 0.40,
}


def _normalize_series(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    mn, mx = s.min(), s.max()
    if pd.isna(mn) or pd.isna(mx) or mx == mn:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - mn) / (mx - mn)


def compute_knowledge_priors(df: pd.DataFrame) -> pd.DataFrame:
    """Adds interpretive prior columns. Mirrors notebook logic exactly."""
    out = df.copy()
    numeric_like = [
        "fault_distance_km", "fault_density", "magnetic_anomaly", "radiometric_anomaly",
        "th_ppm", "u_ppm", "k_pct", "iron_oxide_index", "silica_clay_index",
        "circularity_index", "radial_drainage_score", "rainfall_mm", "temperature_c",
        "weathering_intensity", "heavy_mineral_sand_score", "clay_rich_score",
        "distance_to_coast_km", "lineament_density", "elevation_m",
    ]
    for c in numeric_like:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")

    def _fill(col: str) -> pd.Series:
        s = out[col].copy() if col in out.columns else pd.Series(np.zeros(len(out)))
        return s.fillna(s.median() if not s.isna().all() else 0.0)

    fault_dist = _fill("fault_distance_km")
    fault_density_n = _normalize_series(_fill("fault_density"))
    magnetic_n = _normalize_series(_fill("magnetic_anomaly"))
    radiometric_n = _normalize_series(_fill("radiometric_anomaly"))
    th_n = _normalize_series(_fill("th_ppm"))
    u_n = _normalize_series(_fill("u_ppm"))
    k_n = _normalize_series(_fill("k_pct"))
    iron_n = _normalize_series(_fill("iron_oxide_index"))
    silica_clay_n = _normalize_series(_fill("silica_clay_index"))
    circ_n = _normalize_series(_fill("circularity_index"))
    radial_n = _normalize_series(_fill("radial_drainage_score"))
    rainfall_n = _normalize_series(_fill("rainfall_mm"))
    temp_n = _normalize_series(_fill("temperature_c"))
    weathering_n = _normalize_series(_fill("weathering_intensity"))
    heavy_sand_n = _normalize_series(_fill("heavy_mineral_sand_score"))
    clay_n = _normalize_series(_fill("clay_rich_score"))
    coast_n = 1.0 - _normalize_series(_fill("distance_to_coast_km"))
    elev = _fill("elevation_m")

    lith_prior = out["rock_type"].apply(lambda r: ROCK_SCORES.get(str(r), 0.40))
    tect_prior = out["tectonic_setting"].apply(lambda t: TECTONIC_SCORES.get(str(t), 0.40))

    near_fault = 1.0 - np.clip(fault_dist / 25.0, 0.0, 1.0)
    struct_prior = (0.40 * near_fault + 0.25 * fault_density_n + 0.20 * circ_n + 0.15 * radial_n)

    geophys_prior = (0.30 * magnetic_n + 0.25 * radiometric_n + 0.20 * th_n + 0.15 * u_n + 0.10 * k_n)

    alteration_prior = (0.45 * iron_n + 0.35 * silica_clay_n + 0.20 * weathering_n)

    warm_wet = 0.5 * rainfall_n + 0.5 * temp_n
    weather_prior = (0.45 * clay_n + 0.35 * weathering_n + 0.20 * warm_wet)

    placer_prior = (
        0.40 * heavy_sand_n
        + 0.30 * coast_n
        + 0.30 * (1.0 - np.clip(elev / 2000.0, 0.0, 1.0))
    )

    prior_score = (
        0.24 * lith_prior + 0.12 * tect_prior + 0.18 * struct_prior
        + 0.18 * geophys_prior + 0.12 * alteration_prior
        + 0.10 * weather_prior + 0.06 * placer_prior
    )

    out["lithology_prior"] = np.clip(lith_prior, 0, 1)
    out["structure_prior"] = np.clip(struct_prior, 0, 1)
    out["geophys_prior"] = np.clip(geophys_prior, 0, 1)
    out["alteration_prior"] = np.clip(alteration_prior, 0, 1)
    out["weathering_prior"] = np.clip(weather_prior, 0, 1)
    out["placer_prior"] = np.clip(placer_prior, 0, 1)
    out["prior_score"] = np.clip(prior_score, 0, 1)
    return out


def compute_priors_single(row: Dict[str, Any]) -> Dict[str, float]:
    """Compute prior scores for a single location dict."""
    df = pd.DataFrame([row])
    df = compute_knowledge_priors(df)
    return {
        "lithology": float(df["lithology_prior"].iloc[0]),
        "structure": float(df["structure_prior"].iloc[0]),
        "geophysics": float(df["geophys_prior"].iloc[0]),
        "alteration": float(df["alteration_prior"].iloc[0]),
        "weathering": float(df["weathering_prior"].iloc[0]),
        "placer": float(df["placer_prior"].iloc[0]),
        "overall": float(df["prior_score"].iloc[0]),
    }


# ─── Synthetic dataset (from notebook) ────────────────────────────────────────

def _make_synthetic_dataset(n: int = 1200, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rock_types = list(ROCK_SCORES.keys())
    tectonics = list(TECTONIC_SCORES.keys())
    soils = list(SOIL_SCORES.keys())
    climates = list(CLIMATE_SCORES.keys())
    drainages = list(DRAINAGE_SCORES.keys())

    rock_probs = np.array([0.03, 0.04, 0.03, 0.06, 0.06, 0.22, 0.06, 0.10, 0.08, 0.10, 0.08, 0.05, 0.09, 0.10])
    rock_probs = rock_probs / rock_probs.sum()

    df = pd.DataFrame({
        "rock_type": rng.choice(rock_types, size=n, p=rock_probs),
        "tectonic_setting": rng.choice(tectonics, size=n),
        "soil_type": rng.choice(soils, size=n),
        "climate_class": rng.choice(climates, size=n),
        "drainage_pattern": rng.choice(drainages, size=n),
        "elevation_m": rng.normal(450, 300, n).clip(0, 3000),
        "slope_deg": rng.gamma(2.0, 5.0, n).clip(0, 45),
        "terrain_roughness": rng.uniform(0, 1, n),
        "fault_distance_km": rng.gamma(2.5, 6.0, n).clip(0, 80),
        "fault_density": rng.normal(2.0, 1.0, n).clip(0, 8),
        "magnetic_anomaly": rng.normal(50, 20, n).clip(0, 100),
        "radiometric_anomaly": rng.normal(45, 18, n).clip(0, 100),
        "th_ppm": rng.normal(25, 15, n).clip(0, 120),
        "u_ppm": rng.normal(8, 5, n).clip(0, 50),
        "k_pct": rng.normal(2.5, 1.0, n).clip(0, 10),
        "iron_oxide_index": rng.uniform(0, 1, n),
        "silica_clay_index": rng.uniform(0, 1, n),
        "circularity_index": rng.uniform(0, 1, n),
        "radial_drainage_score": rng.uniform(0, 1, n),
        "rainfall_mm": rng.normal(1400, 500, n).clip(100, 4000),
        "temperature_c": rng.normal(23, 7, n).clip(-5, 40),
        "weathering_intensity": rng.uniform(0, 1, n),
        "heavy_mineral_sand_score": rng.uniform(0, 1, n),
        "clay_rich_score": rng.uniform(0, 1, n),
        "distance_to_coast_km": rng.gamma(2.0, 20.0, n).clip(0, 300),
        "lineament_density": rng.uniform(0, 1, n),
    })
    df = compute_knowledge_priors(df)
    hidden_logit = (
        3.2 * (df["prior_score"] - 0.50)
        + 0.7 * (df["lithology_prior"] - 0.50)
        + 0.5 * (df["structure_prior"] - 0.50)
        + 0.4 * (df["geophys_prior"] - 0.50)
        + rng.normal(0, 0.45, n)
    )
    df[TARGET_COL] = (rng.uniform(0, 1, n) < 1.0 / (1.0 + np.exp(-hidden_logit))).astype(int)
    return df


# ─── Pipeline builder ─────────────────────────────────────────────────────────

def _build_preprocessor(scale: bool = False) -> ColumnTransformer:
    try:
        onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        onehot = OneHotEncoder(handle_unknown="ignore", sparse=False)

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_COLS),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", onehot),
            ]), CATEGORICAL_COLS),
        ],
        remainder="drop",
    )


# ─── Model Service ────────────────────────────────────────────────────────────

class ModelService:
    def __init__(self):
        self._bundle: Optional[Dict[str, Any]] = None

    def load_or_train(self) -> None:
        if MODEL_BUNDLE_PATH.exists():
            logger.info(f"Loading model bundle from {MODEL_BUNDLE_PATH}")
            with open(MODEL_BUNDLE_PATH, "rb") as f:
                self._bundle = pickle.load(f)
        else:
            logger.info("No saved model found — training on synthetic dataset…")
            self._train_and_save()

    def _train_and_save(self) -> None:
        df = _make_synthetic_dataset(n=1200)
        X = df[NUMERIC_COLS + CATEGORICAL_COLS]
        y = df[TARGET_COL].astype(int)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
        )

        logistic_pipe = Pipeline([
            ("preprocessor", _build_preprocessor(scale=True)),
            ("model", LogisticRegression(max_iter=4000, class_weight="balanced", solver="lbfgs")),
        ])
        rf_pipe = Pipeline([
            ("preprocessor", _build_preprocessor(scale=False)),
            ("model", RandomForestClassifier(
                n_estimators=300, max_depth=None, min_samples_split=4,
                min_samples_leaf=2, class_weight="balanced_subsample",
                random_state=RANDOM_STATE, n_jobs=-1,
            )),
        ])

        logistic_pipe.fit(X_train, y_train)
        rf_pipe.fit(X_train, y_train)

        # Feature importances from RF
        prep = rf_pipe.named_steps["preprocessor"]
        rf_model = rf_pipe.named_steps["model"]
        try:
            feat_names = prep.get_feature_names_out()
        except Exception:
            feat_names = [f"f{i}" for i in range(rf_model.n_features_in_)]

        importances = pd.DataFrame({
            "feature": feat_names,
            "importance": rf_model.feature_importances_,
        }).sort_values("importance", ascending=False).reset_index(drop=True)

        self._bundle = {
            "logistic_pipe": logistic_pipe,
            "rf_pipe": rf_pipe,
            "feature_importances": importances,
            "X_test": X_test,
            "y_test": y_test,
            "categorical_cols": CATEGORICAL_COLS,
            "numeric_cols": NUMERIC_COLS,
        }

        MODEL_BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(MODEL_BUNDLE_PATH, "wb") as f:
            pickle.dump(self._bundle, f)
        logger.info(f"Model bundle saved to {MODEL_BUNDLE_PATH}")

    def _ensure_loaded(self) -> None:
        if self._bundle is None:
            self.load_or_train()

    def predict_single(self, location: Dict[str, Any]) -> Dict[str, Any]:
        self._ensure_loaded()
        b = self._bundle

        row = pd.DataFrame([location])
        row = compute_knowledge_priors(row)
        X = row[NUMERIC_COLS + CATEGORICAL_COLS]

        logistic_prob = float(b["logistic_pipe"].predict_proba(X)[0, 1])
        rf_prob = float(b["rf_pipe"].predict_proba(X)[0, 1])

        # Ensemble: 35% logistic + 65% RF (from notebook)
        ensemble_prob = 0.35 * logistic_prob + 0.65 * rf_prob
        uncertainty = float(np.std([logistic_prob, rf_prob]))

        # Prior scores
        priors = compute_priors_single(location)
        prior_score = priors["overall"]

        # Final score: 60% ensemble + 40% prior (blended exploration score)
        final_score = _clamp(0.60 * ensemble_prob + 0.40 * prior_score)
        score_pct = round(final_score * 100, 1)

        if score_pct >= 70:
            prediction, category = "High Potential", "HIGH"
        elif score_pct >= 40:
            prediction, category = "Moderate Potential", "MEDIUM"
        else:
            prediction, category = "Low Potential", "LOW"

        confidence = round((1.0 - uncertainty) * 100, 1)

        # Feature importances
        feat_imp = b["feature_importances"]
        feature_importance = [
            {"feature": _clean_feat_name(r["feature"]), "importance": round(float(r["importance"]), 4)}
            for _, r in feat_imp.head(12).iterrows()
        ]

        # SHAP approximation via feature importances + direction heuristics
        shap_values = self._compute_shap_approx(row, feat_imp)

        pos = [s for s in shap_values if s["shap"] > 0][:4]
        neg = [s for s in shap_values if s["shap"] < 0][:4]

        return {
            "probability": round(ensemble_prob, 4),
            "prediction": prediction,
            "category": category,
            "score": score_pct,
            "confidence": confidence,
            "prior_score": round(prior_score, 4),
            "prior_scores": {
                "lithology": round(priors["lithology"], 3),
                "structure": round(priors["structure"], 3),
                "geophysics": round(priors["geophysics"], 3),
                "alteration": round(priors["alteration"], 3),
                "weathering": round(priors["weathering"], 3),
                "placer": round(priors["placer"], 3),
            },
            "feature_importance": feature_importance,
            "shap_values": shap_values[:10],
            "top_positive_features": pos,
            "top_negative_features": neg,
            "model_probabilities": {
                "logistic": round(logistic_prob, 4),
                "random_forest": round(rf_prob, 4),
                "ensemble": round(ensemble_prob, 4),
            },
            "uncertainty": round(uncertainty, 4),
        }

    def predict_batch(self, df_input: pd.DataFrame) -> pd.DataFrame:
        self._ensure_loaded()
        b = self._bundle
        df_input = compute_knowledge_priors(df_input)
        X = df_input[NUMERIC_COLS + CATEGORICAL_COLS]

        log_probs = b["logistic_pipe"].predict_proba(X)[:, 1]
        rf_probs = b["rf_pipe"].predict_proba(X)[:, 1]
        ensemble = 0.35 * log_probs + 0.65 * rf_probs
        prior_scores = df_input["prior_score"].values
        final_scores = np.clip(0.60 * ensemble + 0.40 * prior_scores, 0, 1)

        cats = np.where(final_scores >= 0.70, "High",
               np.where(final_scores >= 0.40, "Moderate", "Low"))
        conf = np.clip((1.0 - np.abs(ensemble - 0.5) * 2) * 100, 0, 100)

        result = df_input.copy()
        result["probability"] = np.round(ensemble, 4)
        result["final_score"] = np.round(final_scores, 4)
        result["score_pct"] = np.round(final_scores * 100, 1)
        result["prediction"] = [f"{c} Potential" for c in cats]
        result["category"] = cats
        result["confidence_pct"] = np.round(conf, 1)
        result["prior_score"] = np.round(prior_scores, 4)
        return result

    def get_feature_importances(self) -> List[Dict]:
        self._ensure_loaded()
        feat_imp = self._bundle["feature_importances"]
        return [
            {"feature": _clean_feat_name(r["feature"]), "importance": round(float(r["importance"]), 4)}
            for _, r in feat_imp.head(15).iterrows()
        ]

    def _compute_shap_approx(self, row: pd.DataFrame, feat_imp: pd.DataFrame) -> List[Dict]:
        """
        Approximate SHAP values using feature importance × (value - median) direction.
        Returns top features sorted by absolute contribution.
        """
        results = []
        for _, r in feat_imp.head(15).iterrows():
            feat = r["feature"]
            imp = float(r["importance"])
            clean = _clean_feat_name(feat)

            # Try to get raw value for direction
            raw_feat = feat.replace("num__", "").replace("cat__", "").split("_")[0]
            val = None
            for col in NUMERIC_COLS + CATEGORICAL_COLS:
                if col in row.columns and (col == raw_feat or col.startswith(raw_feat)):
                    val = row[col].iloc[0]
                    break

            if val is not None and isinstance(val, (int, float)) and not math.isnan(float(val)):
                direction = 1 if float(val) > 0.5 else -1
                shap_v = round(direction * imp * 0.6, 4)
            else:
                shap_v = round(imp * 0.3, 4)

            results.append({"feature": clean, "shap": shap_v, "importance": round(imp, 4)})

        results.sort(key=lambda x: abs(x["shap"]), reverse=True)
        return results


def _clean_feat_name(name: str) -> str:
    """Convert sklearn pipeline feature names to human-readable labels."""
    name = name.replace("num__", "").replace("cat__", "")
    label_map = {
        "prior_score": "Overall Prior Score",
        "lithology_prior": "Lithology Prior",
        "structure_prior": "Structure Prior",
        "geophys_prior": "Geophysical Prior",
        "alteration_prior": "Alteration Prior",
        "weathering_prior": "Weathering Prior",
        "placer_prior": "Placer Prior",
        "fault_distance_km": "Fault Distance (km)",
        "fault_density": "Fault Density",
        "magnetic_anomaly": "Magnetic Anomaly",
        "radiometric_anomaly": "Radiometric Anomaly",
        "th_ppm": "Thorium (ppm)",
        "u_ppm": "Uranium (ppm)",
        "k_pct": "Potassium (%)",
        "iron_oxide_index": "Iron-Oxide Index",
        "silica_clay_index": "Silica-Clay Index",
        "circularity_index": "Circularity Index",
        "radial_drainage_score": "Radial Drainage Score",
        "clay_rich_score": "Clay-Rich Score",
        "weathering_intensity": "Weathering Intensity",
        "heavy_mineral_sand_score": "Heavy Mineral Sand",
        "distance_to_coast_km": "Distance to Coast (km)",
        "lineament_density": "Lineament Density",
        "rainfall_mm": "Rainfall (mm/yr)",
        "temperature_c": "Temperature (°C)",
        "elevation_m": "Elevation (m)",
        "slope_deg": "Slope (°)",
        "terrain_roughness": "Terrain Roughness",
    }
    for k, v in label_map.items():
        if name.startswith(k):
            return v
    # OneHot category names: e.g. "rock_type_carbonatite"
    for cat in CATEGORICAL_COLS:
        if name.startswith(cat + "_"):
            val = name[len(cat) + 1:]
            return f"{cat.replace('_', ' ').title()}: {val.replace('_', ' ').title()}"
    return name.replace("_", " ").title()


# Singleton
model_service = ModelService()
