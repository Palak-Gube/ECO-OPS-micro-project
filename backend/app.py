"""
Predict API contract (matches training `FEATURES`):

- RAW: GFA, Occupancy, Year Built, Borough, Primary property type — from the client.
- ENGINEERED: Building_Age, GFA_per_Year — derived here (Option 1); not entered in the form.
- ENERGY PROXIES: LL84 intensity / WN EUI columns — optional in JSON; if omitted, the
  fitted pipeline imputes them (training medians), so online metrics differ from offline
  test R² when those fields are present in the row.
"""
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from supabase import Client, create_client

# =======================
# INIT APP (ONLY ONCE)
# =======================
app = Flask(__name__, template_folder='../templates', static_folder='../static')
CORS(app)

# =======================
# LOAD MODEL BUNDLE
# =======================
MODEL_PATH = Path(__file__).resolve().parent / "models_bundle.pkl"
bundle = joblib.load(MODEL_PATH)
models = bundle["models"]
training_meta = bundle.get("meta", {})
weights = training_meta.get(
    "ensemble_weights",
    {"xgboost": 0.5, "random_forest": 0.3, "ridge": 0.2},
)
target_bounds = training_meta.get("target_bounds", {"min": 0.0, "max": 350.0})
active_models = training_meta.get("active_models", ["xgboost", "random_forest", "ridge"])
type_quantile_bounds = training_meta.get("type_quantile_bounds", {})
ENERGY_PROXY_NUMERIC = list(training_meta.get("energy_proxy_numeric", []))

# Categories learned by the fitted one-hot encoder (from xgboost pipeline)
_xgb_cat_pipe = models["xgboost"].named_steps["prep"].named_transformers_["cat"].named_steps["onehot"]
KNOWN_BOROUGHS = set(map(str, _xgb_cat_pipe.categories_[0]))
KNOWN_PROPERTY_TYPES = set(map(str, _xgb_cat_pipe.categories_[1]))

# =======================
# SUPABASE SETUP
# =======================
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_ANON_KEY")
supabase: Client | None = None
if SUPABASE_URL and SUPABASE_KEY:
    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

print("Loaded models:", list(models.keys()))
print("Training metadata:", training_meta)


def normalize_borough(value: str) -> str:
    raw = str(value or "").strip().lower().replace("_", " ")
    mapping = {
        "manhattan": "MANHATTAN",
        "brooklyn": "BROOKLYN",
        "bronx": "BRONX",
        "queens": "QUEENS",
        "staten island": "STATEN IS",
        "staten is": "STATEN IS",
    }
    candidate = mapping.get(raw, str(value or "").strip().upper())
    if candidate in KNOWN_BOROUGHS:
        return candidate
    return "MANHATTAN" if "MANHATTAN" in KNOWN_BOROUGHS else next(iter(KNOWN_BOROUGHS))


def normalize_property_type(value: str) -> str:
    raw = str(value or "").strip().lower()
    mapping = {
        "office": "Office",
        "multifamily": "Multifamily Housing",
        "multifamily housing": "Multifamily Housing",
        "hotel": "Hotel",
        "warehouse": "Warehouse",
        "retail": "Retail Store",
        "school": "K-12 School",
        "hospital": "Hospital (General Medical & Surgical)",
    }
    candidate = mapping.get(raw, str(value or "").strip())
    if candidate in KNOWN_PROPERTY_TYPES:
        return candidate
    # Case-insensitive fallback to known category if exact string differs.
    low_map = {k.lower(): k for k in KNOWN_PROPERTY_TYPES}
    if candidate.lower() in low_map:
        return low_map[candidate.lower()]
    return "Office" if "Office" in KNOWN_PROPERTY_TYPES else next(iter(KNOWN_PROPERTY_TYPES))


def compute_weighted_ensemble(xgb_val: float, rf_val: float, ridge_val: float) -> float:
    pred_map = {
        "xgboost": float(xgb_val),
        "random_forest": float(rf_val),
        "ridge": float(ridge_val),
    }
    total_w = 0.0
    weighted_sum = 0.0
    for name, pred in pred_map.items():
        w = float(weights.get(name, 0.0))
        weighted_sum += w * pred
        total_w += w
    if total_w <= 0:
        ensemble = float(np.mean(list(pred_map.values())))
    else:
        ensemble = weighted_sum / total_w
    lo = float(target_bounds.get("min", 0.0))
    hi = float(target_bounds.get("max", 350.0))
    return float(np.clip(ensemble, lo, hi))


def efficiency_band(eui_value: float) -> str:
    if eui_value < 50:
        return "Excellent"
    if eui_value < 100:
        return "Moderate"
    return "Poor"


def _is_provided_energy_value(v: Any) -> bool:
    if v is None or (isinstance(v, str) and str(v).strip() == ""):
        return False
    if isinstance(v, (float, np.floating)) and np.isnan(v):
        return False
    return True


def build_model_input_from_request(
    data: dict,
    *,
    current_year: int,
) -> tuple[pd.DataFrame, dict]:
    """
    Build a single-row DataFrame with the same columns the training pipelines expect.
    Derives engineered features from raw fields; energy proxies use client values or NaN.
    """
    gfa = float(data.get("area", 0))
    occupancy = float(data.get("occupancy", 0))
    year_built = int(float(data.get("year", 2000)))
    borough = normalize_borough(data.get("borough", ""))
    property_type = normalize_property_type(data.get("type", ""))
    building_age = max(0, current_year - year_built)
    gfa_per_year = gfa / (building_age + 1.0)

    row: dict = {
        "Property GFA - Self-Reported (ft²)": gfa,
        "Occupancy": occupancy,
        "Year Built": year_built,
        "Borough": borough,
        "Primary Property Type - Portfolio Manager-Calculated": property_type,
        "Building_Age": building_age,
        "GFA_per_Year": gfa_per_year,
    }
    energy_provided: list[str] = []
    for col in ENERGY_PROXY_NUMERIC:
        raw = data.get(col)
        if _is_provided_energy_value(raw):
            try:
                row[col] = float(raw)
                energy_provided.append(col)
            except (TypeError, ValueError):
                row[col] = np.nan
        else:
            row[col] = np.nan

    meta = {
        "engineered_derived": {
            "Building_Age": float(building_age),
            "GFA_per_Year": float(gfa_per_year),
            "reference_year": int(current_year),
        },
        "energy_proxies": {
            "columns": list(ENERGY_PROXY_NUMERIC),
            "provided": energy_provided,
            "imputed_by_pipeline": [
                c for c in ENERGY_PROXY_NUMERIC if c not in energy_provided
            ],
        },
    }
    return pd.DataFrame([row]), meta


def build_response_payload(
    *,
    gfa: float,
    occupancy: float,
    year_built: int,
    borough: str,
    property_type: str,
    xgb_val: float,
    rf_val: float,
    ridge_val: float,
    feature_context: dict | None = None,
) -> dict:
    weighted_ensemble = compute_weighted_ensemble(xgb_val, rf_val, ridge_val)
    best_single = str(training_meta.get("best_single_model_by_rmse", "xgboost"))
    use_weighted = bool(training_meta.get("use_weighted_ensemble", True))
    best_single_val = {
        "xgboost": float(xgb_val),
        "random_forest": float(rf_val),
        "ridge": float(ridge_val),
    }.get(best_single, float(xgb_val))
    ensemble_eui = float(weighted_ensemble if use_weighted else best_single_val)
    calibration = {"applied": False}
    if property_type in type_quantile_bounds:
        b = type_quantile_bounds[property_type]
        lo = float(b.get("p05", ensemble_eui))
        hi = float(b.get("p95", ensemble_eui))
        calibrated = float(np.clip(ensemble_eui, lo, hi))
        calibration = {
            "applied": True,
            "before": float(ensemble_eui),
            "after": float(calibrated),
            "bounds": {"p05": lo, "p95": hi, "median": float(b.get("median", calibrated))},
            "sample_count": int(b.get("count", 0)),
        }
        ensemble_eui = calibrated
    model_map = {
        "xgboost": float(xgb_val),
        "random_forest": float(rf_val),
        "ridge": float(ridge_val),
    }
    conf_values = np.array(
        [model_map[m] for m in active_models if m in model_map],
        dtype=float,
    )
    if conf_values.size == 0:
        conf_values = np.array([weighted_ensemble], dtype=float)
    std = float(np.std(conf_values))
    mean_abs = float(max(abs(np.mean(conf_values)), 1e-6))
    rel_std = std / mean_abs
    confidence = float(np.clip(100.0 * (1.0 - min(rel_std, 1.0)), 0.0, 100.0))

    out: dict = {
        "input": {
            "gfa": float(gfa),
            "occupancy": float(occupancy),
            "year_built": int(year_built),
            "borough": borough,
            "property_type": property_type,
        },
        "models": {
            "xgboost": float(xgb_val),
            "random_forest": float(rf_val),
            "ridge": float(ridge_val),
        },
        "ensemble": {
            "value": float(ensemble_eui),
            "mode": "weighted_ensemble" if use_weighted else f"best_single:{best_single}",
            "weights": {
                "xgboost": float(weights.get("xgboost", 0.0)),
                "random_forest": float(weights.get("random_forest", 0.0)),
                "ridge": float(weights.get("ridge", 0.0)),
            },
            "confidence": confidence,
            "band": efficiency_band(ensemble_eui),
            "calibration": calibration,
        },
    }
    if feature_context is not None:
        out["features"] = feature_context
    return out

# =======================
# ROUTES
# =======================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/form')
def form():
    return render_template('form.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')


# =======================
# PREDICT API
# =======================

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        print("Incoming:", data)

        year_built = int(float(data.get("year", 2000)))
        gfa = float(data.get("area", 0))
        if gfa <= 0:
            return jsonify({"error": "Property GFA must be greater than 0."}), 400
        if year_built < 1800 or year_built > 2026:
            return jsonify({"error": "Year Built must be between 1800 and 2026."}), 400

        current_year = int(training_meta.get("reference_year", 2026))
        input_row, feature_context = build_model_input_from_request(
            data, current_year=current_year
        )
        gfa = float(input_row["Property GFA - Self-Reported (ft²)"].iloc[0])
        occupancy = float(input_row["Occupancy"].iloc[0])
        borough = str(input_row["Borough"].iloc[0])
        property_type = str(
            input_row["Primary Property Type - Portfolio Manager-Calculated"].iloc[0]
        )

        # =========================
        # DEBUG
        # =========================
        print("FINAL INPUT:\n", input_row)

        # =========================
        # PREDICTION
        # =========================
        xgb_val = models["xgboost"].predict(input_row)[0]
        rf_val = models["random_forest"].predict(input_row)[0]
        ridge_val = models["ridge"].predict(input_row)[0]

        print("Predictions:", rf_val, xgb_val, ridge_val)
        payload = build_response_payload(
            gfa=gfa,
            occupancy=occupancy,
            year_built=year_built,
            borough=borough,
            property_type=property_type,
            xgb_val=xgb_val,
            rf_val=rf_val,
            ridge_val=ridge_val,
            feature_context=feature_context,
        )

        # =========================
        # SAVE TO SUPABASE
        # =========================
        if supabase is not None:
            supabase.table("predictions").insert({
                "gfa": gfa,
                "occupancy": occupancy,
                "year_built": year_built,
                "borough": borough,
                "property_type": property_type,
                "xgb": float(xgb_val),
                "rf": float(rf_val),
                "ridge": float(ridge_val),
                "ensemble": float(payload["ensemble"]["value"]),
                "efficiency_band": payload["ensemble"]["band"],
                "confidence": float(payload["ensemble"]["confidence"]),
            }).execute()

        # =========================
        # RETURN RESPONSE
        # =========================
        return jsonify(payload)

    except Exception as e:
        print("ERROR:", e)
        return jsonify({"error": str(e)}), 400


@app.route("/latest_prediction", methods=["GET"])
def latest_prediction():
    if supabase is None:
        return jsonify({"error": "Supabase is not configured."}), 503
    try:
        res = (
            supabase.table("predictions")
            .select("*")
            .order("id", desc=True)
            .limit(1)
            .execute()
        )
        records = res.data or []
        if not records:
            return jsonify({"error": "No predictions found."}), 404
        return jsonify(records[0])
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/model_diagnostics", methods=["GET"])
def model_diagnostics():
    try:
        return jsonify(
            {
                "models": list(models.keys()),
                "meta": training_meta,
            }
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True)