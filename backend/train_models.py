"""
Train ECO-OPS regressors with the exact frontend input schema.

Models:
- XGBoost Regressor
- Random Forest Regressor
- RidgeCV (linear, with LL84 energy proxy numerics)

Run:
    python backend/train_models.py --data "outputs/cleaned.csv"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBRegressor
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "xgboost is required. Install with `pip install xgboost`."
    ) from exc


REFERENCE_YEAR = 2026
RAW_FEATURES = [
    "Property GFA - Self-Reported (ft²)",
    "Occupancy",
    "Year Built",
    "Borough",
    "Primary Property Type - Portfolio Manager-Calculated",
]
ENGINEERED_FEATURES = ["Building_Age", "GFA_per_Year"]
ENERGY_PROXY_NUMERIC = []
FEATURES = RAW_FEATURES + ENGINEERED_FEATURES + ENERGY_PROXY_NUMERIC
TARGET = "Site EUI (kBtu/ft²)"

# Scaled numerics + wide one-hot: small/moderate alphas; very large alpha → intercept-only.
RIDGE_ALPHAS = np.logspace(-8, 2.5, 42)
RIDGE_INNER_CV = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to training CSV (cleaned/preprocessed dataset).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="backend/models_bundle.pkl",
        help="Output path for serialized model bundle.",
    )
    parser.add_argument(
        "--metrics-out",
        type=str,
        default="backend/model_metrics.json",
        help="Output path for metrics JSON.",
    )
    return parser.parse_args()


def clean_numeric(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(
        df[col].astype(str).str.replace(",", "", regex=False), errors="coerce"
    )


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["Property GFA - Self-Reported (ft²)"] = clean_numeric(
        work, "Property GFA - Self-Reported (ft²)"
    )
    work["Occupancy"] = clean_numeric(work, "Occupancy")
    work["Year Built"] = clean_numeric(work, "Year Built")
    work["Site EUI (kBtu/ft²)"] = clean_numeric(work, "Site EUI (kBtu/ft²)")

    work["Building_Age"] = REFERENCE_YEAR - work["Year Built"]
    work["Building_Age"] = work["Building_Age"].clip(lower=0)
    work["GFA_per_Year"] = work["Property GFA - Self-Reported (ft²)"] / (
        work["Building_Age"] + 1
    )

    for col in ENERGY_PROXY_NUMERIC:
        if col in work.columns:
            work[col] = clean_numeric(work, col)

    work = work.dropna(subset=[TARGET, "Property GFA - Self-Reported (ft²)"])
    return work


def build_type_quantile_bounds(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    tcol = "Primary Property Type - Portfolio Manager-Calculated"
    bounds: dict[str, dict[str, float]] = {}
    grouped = df.groupby(tcol, dropna=True)[TARGET]
    for t, s in grouped:
        s = pd.to_numeric(s, errors="coerce").dropna()
        if len(s) < 40:
            continue
        bounds[str(t)] = {
            "p05": float(s.quantile(0.05)),
            "p95": float(s.quantile(0.95)),
            "median": float(s.quantile(0.50)),
            "count": int(len(s)),
        }
    return bounds


def filter_type_outliers(
    df: pd.DataFrame,
    low_q: float = 0.01,
    high_q: float = 0.99,
    min_group_size: int = 80,
) -> pd.DataFrame:
    """
    Remove extreme target values within each property type to reduce heavy-tail bias.
    """
    tcol = "Primary Property Type - Portfolio Manager-Calculated"
    keep_mask = pd.Series(False, index=df.index)
    for t, idx in df.groupby(tcol).groups.items():
        part = df.loc[idx, TARGET]
        part = pd.to_numeric(part, errors="coerce")
        valid_idx = part.dropna().index
        if len(valid_idx) == 0:
            continue
        if len(valid_idx) < min_group_size:
            keep_mask.loc[valid_idx] = True
            continue
        lo = float(part.loc[valid_idx].quantile(low_q))
        hi = float(part.loc[valid_idx].quantile(high_q))
        inside = valid_idx[(part.loc[valid_idx] >= lo) & (part.loc[valid_idx] <= hi)]
        keep_mask.loc[inside] = True
    out = df.loc[keep_mask].copy()
    return out


def make_preprocessor() -> ColumnTransformer:
    num_cols = [
        "Property GFA - Self-Reported (ft²)",
        "Occupancy",
        "Year Built",
        "Building_Age",
        "GFA_per_Year",
    ]
    cat_cols = [
        "Borough",
        "Primary Property Type - Portfolio Manager-Calculated",
    ]

    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )


def model_pipeline(model) -> Pipeline:
    return Pipeline([("prep", make_preprocessor()), ("model", model)])


def make_custom_preprocessor(
    num_cols: list[str],
    cat_cols: list[str],
    use_poly_for_num: bool = False,
) -> ColumnTransformer:
    if use_poly_for_num:
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ]
        )
    else:
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )


def model_pipeline_custom(
    model,
    num_cols: list[str],
    cat_cols: list[str],
    use_poly_for_num: bool = False,
) -> Pipeline:
    return Pipeline(
        [
            (
                "prep",
                make_custom_preprocessor(
                    num_cols=num_cols,
                    cat_cols=cat_cols,
                    use_poly_for_num=use_poly_for_num,
                ),
            ),
            ("model", model),
        ]
    )


def evaluate(name: str, pipe: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict:
    pred = pipe.predict(x_test)
    mae = float(mean_absolute_error(y_test, pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    r2 = float(r2_score(y_test, pred))
    print(f"{name:16s} | R2={r2:.4f} | MAE={mae:.3f} | RMSE={rmse:.3f}")
    return {"model": name, "r2": r2, "mae": mae, "rmse": rmse}


def inverse_rmse_weights(metrics: list[dict]) -> dict[str, float]:
    inv = {}
    for m in metrics:
        rmse = max(float(m["rmse"]), 1e-8)
        inv[m["model"]] = 1.0 / rmse
    total = sum(inv.values())
    return {k: float(v / total) for k, v in inv.items()}


def quality_gate_models(
    metrics: list[dict],
    min_r2: float = 0.20,
    max_rmse_multiplier: float = 6.0,
) -> tuple[list[str], list[str]]:
    """
    Keep models with decent R² and RMSE within max_rmse_multiplier of the best RMSE.
    Multiplier is wide so diverse learners (linear vs trees) stay in the ensemble.
    """
    best_rmse = min(float(m["rmse"]) for m in metrics)
    keep = []
    drop = []
    for m in metrics:
        name = str(m["model"])
        r2 = float(m["r2"])
        rmse = float(m["rmse"])
        if r2 >= min_r2 and rmse <= (best_rmse * max_rmse_multiplier):
            keep.append(name)
        else:
            drop.append(name)

    if not keep:
        # Always keep at least the best-RMSE model.
        best_model = min(metrics, key=lambda x: float(x["rmse"]))["model"]
        keep = [str(best_model)]
        drop = [str(m["model"]) for m in metrics if str(m["model"]) != str(best_model)]
    return keep, drop


def diversity_adjusted_weights(
    base_weights: dict[str, float], pred_corr: pd.DataFrame
) -> dict[str, float]:
    """
    Reduce weight for highly correlated base models.
    factor_i = 1 - mean(corr(i, others)), bounded to [0.1, 1.0].
    """
    factors: dict[str, float] = {}
    for m in base_weights:
        others = [o for o in base_weights if o != m]
        if not others:
            factors[m] = 1.0
            continue
        mean_corr = float(pred_corr.loc[m, others].mean())
        factors[m] = float(np.clip(1.0 - mean_corr, 0.1, 1.0))

    adjusted = {m: base_weights[m] * factors[m] for m in base_weights}
    total = sum(adjusted.values())
    if total <= 0:
        return base_weights
    return {k: float(v / total) for k, v in adjusted.items()}


def get_feature_names(pipe: Pipeline) -> list[str]:
    prep = pipe.named_steps["prep"]
    return list(prep.get_feature_names_out())


def model_importance_map(model_name: str, pipe: Pipeline) -> dict[str, float]:
    names = get_feature_names(pipe)
    model = pipe.named_steps["model"]
    vals = np.zeros(len(names), dtype=float)

    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float).ravel()
        vals = np.abs(coef)
    else:
        return {}

    if vals.size != len(names):
        # Defensive check for any edge mismatch
        n = min(vals.size, len(names))
        names = names[:n]
        vals = vals[:n]

    total = float(np.sum(np.abs(vals)))
    if total <= 0:
        return {n: 0.0 for n in names}
    return {n: float(v / total) for n, v in zip(names, vals)}


def top_n(d: dict[str, float], n: int = 12) -> list[dict]:
    items = sorted(d.items(), key=lambda x: x[1], reverse=True)[:n]
    return [{"feature": k, "importance": float(v)} for k, v in items]


def office_school_probe(
    *,
    xgb: Pipeline,
    rf: Pipeline,
    ridge: Pipeline,
    gfa: float = 45000.0,
    occ: float = 85.0,
    year_built: int = 1978,
    borough: str = "Brooklyn",
) -> dict:
    age = max(0, REFERENCE_YEAR - year_built)
    gfa_per_year = gfa / (age + 1.0)
    proxy_nan = {c: np.nan for c in ENERGY_PROXY_NUMERIC}

    def row(p_type: str) -> pd.DataFrame:
        base = {
            "Property GFA - Self-Reported (ft²)": gfa,
            "Occupancy": occ,
            "Year Built": year_built,
            "Borough": borough,
            "Primary Property Type - Portfolio Manager-Calculated": p_type,
            "Building_Age": age,
            "GFA_per_Year": gfa_per_year,
        }
        base.update(proxy_nan)
        return pd.DataFrame([base])

    office = row("Office")
    school = row("K-12 School")

    preds = {}
    for name, pipe in [("xgboost", xgb), ("random_forest", rf), ("ridge", ridge)]:
        o = float(pipe.predict(office)[0])
        s = float(pipe.predict(school)[0])
        preds[name] = {"office": o, "school": s, "abs_diff": abs(o - s)}
    return preds


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    df = pd.read_csv(data_path, low_memory=False)
    for col in RAW_FEATURES + [TARGET]:
        if col not in df.columns:
            raise KeyError(f"Missing required column: {col}")
    missing_proxy = [c for c in ENERGY_PROXY_NUMERIC if c not in df.columns]
    if missing_proxy:
        raise KeyError(
            "Training CSV must include LL84 energy proxy columns for high-signal models. "
            f"Missing: {missing_proxy}"
        )

    df = build_features(df)
    before_n = len(df)
    df = filter_type_outliers(df, low_q=0.01, high_q=0.99, min_group_size=80)
    print(f"Rows after type outlier filter: {len(df)} (removed {before_n - len(df)})")
    type_bounds = build_type_quantile_bounds(df)
    x = df[FEATURES]
    y = df[TARGET].astype(float)
    # Bounds for API output clipping only — do not clip `y` here: LL84 proxies
    # (especially Weather Normalized Site EUI) track raw Site EUI closely; clipping
    # the target without the same transform on those proxies collapses linear signal
    # and tanks Ridge / ensemble linearity.
    y_lo = float(y.quantile(0.005))
    y_hi = float(y.quantile(0.995))

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    num_cols_full = [
        "Property GFA - Self-Reported (ft²)",
        "Occupancy",
        "Year Built",
        "Building_Age",
        "GFA_per_Year",
        *ENERGY_PROXY_NUMERIC,
    ]
    num_cols_rf = [
        "Property GFA - Self-Reported (ft²)",
        "Occupancy",
        "Building_Age",
        *ENERGY_PROXY_NUMERIC,
    ]
    cat_cols = [
        "Borough",
        "Primary Property Type - Portfolio Manager-Calculated",
    ]

    # Model diversity setup:
    # - XGBoost: full numeric + categoricals
    # - RF: slightly slimmer structural numerics + same energy proxies
    # - Ridge: linear stack on scaled numerics + one-hot (RidgeCV for stable alpha)
    xgb = model_pipeline_custom(
        XGBRegressor(
            n_estimators=400,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.85,
            random_state=42,
            objective="reg:squarederror",
        ),
        num_cols=num_cols_full,
        cat_cols=cat_cols,
    )
    rf = model_pipeline_custom(
        RandomForestRegressor(
            n_estimators=400,
            max_depth=20,
            min_samples_leaf=2,
            max_features="sqrt",
            bootstrap=True,
            random_state=42,
            n_jobs=-1,
        ),
        num_cols=num_cols_rf,
        cat_cols=cat_cols,
    )
    ridge = model_pipeline_custom(
        RidgeCV(alphas=RIDGE_ALPHAS, cv=RIDGE_INNER_CV),
        num_cols=num_cols_full,
        cat_cols=cat_cols,
        use_poly_for_num=False,
    )

    xgb.fit(x_train, y_train)
    rf.fit(x_train, y_train)
    ridge.fit(x_train, y_train)

    metrics = [
        evaluate("xgboost", xgb, x_test, y_test),
        evaluate("random_forest", rf, x_test, y_test),
        evaluate("ridge", ridge, x_test, y_test),
    ]
    active_models, dropped_models = quality_gate_models(metrics)
    active_metrics = [m for m in metrics if m["model"] in active_models]
    base_weights = inverse_rmse_weights(active_metrics)

    preds = {
        "xgboost": xgb.predict(x_test),
        "random_forest": rf.predict(x_test),
        "ridge": ridge.predict(x_test),
    }
    pred_df = pd.DataFrame(preds)
    pred_corr = pred_df.corr().fillna(0.0)
    active_corr = pred_df[active_models].corr().fillna(0.0)
    weights = diversity_adjusted_weights(base_weights, pred_corr)
    full_weights = {k: 0.0 for k in preds.keys()}
    full_weights.update(weights)
    print("Base weights (inverse RMSE):", base_weights)
    print("Active models:", active_models)
    print("Dropped models:", dropped_models)
    print("Prediction correlation (all):\n", pred_corr.round(4))
    print("Prediction correlation (active):\n", active_corr.round(4))
    print("Diversity-adjusted weights:", full_weights)

    ensemble_pred = np.zeros_like(preds["xgboost"], dtype=float)
    for m in active_models:
        ensemble_pred += float(full_weights[m]) * preds[m]
    ensemble_metrics = {
        "model": "ensemble_weighted",
        "r2": float(r2_score(y_test, ensemble_pred)),
        "mae": float(mean_absolute_error(y_test, ensemble_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, ensemble_pred))),
    }
    print(
        f"ensemble_weighted | R2={ensemble_metrics['r2']:.4f} | "
        f"MAE={ensemble_metrics['mae']:.3f} | RMSE={ensemble_metrics['rmse']:.3f}"
    )
    metrics.append(ensemble_metrics)
    best_single = min(active_metrics, key=lambda x: float(x["rmse"]))
    use_weighted_ensemble = float(ensemble_metrics["rmse"]) <= float(best_single["rmse"]) * 1.02

    xgb_imp = model_importance_map("xgboost", xgb)
    rf_imp = model_importance_map("random_forest", rf)
    ridge_imp = model_importance_map("ridge", ridge)
    probe = office_school_probe(xgb=xgb, rf=rf, ridge=ridge)

    diagnostics = {
        "top_features": {
            "xgboost": top_n(xgb_imp, 15),
            "random_forest": top_n(rf_imp, 15),
            "ridge": top_n(ridge_imp, 15),
        },
        "office_vs_school_probe": probe,
        "prediction_correlation": pred_corr.to_dict(),
        "active_models": active_models,
        "dropped_models": dropped_models,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "models": {
                "xgboost": xgb,
                "random_forest": rf,
                "ridge": ridge,
            },
            "meta": {
                "reference_year": REFERENCE_YEAR,
                "features": FEATURES,
                "energy_proxy_numeric": ENERGY_PROXY_NUMERIC,
                "target": TARGET,
                "ensemble_weights": full_weights,
                "ensemble_base_weights": base_weights,
                "prediction_correlation": pred_corr.to_dict(),
                "target_bounds": {
                    "min": float(y_lo),
                    "max": float(y_hi),
                },
                "type_quantile_bounds": type_bounds,
                "best_model_by_rmse": str(min(metrics, key=lambda x: float(x["rmse"]))["model"]),
                "best_single_model_by_rmse": str(best_single["model"]),
                "use_weighted_ensemble": bool(use_weighted_ensemble),
                "active_models": active_models,
                "dropped_models": dropped_models,
                "diagnostics": diagnostics,
            },
        },
        out_path,
    )
    print(f"Saved models to {out_path}")

    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2)
    print(f"Saved metrics to {metrics_path}")

    diag_path = metrics_path.parent / "model_diagnostics.json"
    with diag_path.open("w", encoding="utf-8") as fp:
        json.dump(diagnostics, fp, indent=2)
    print(f"Saved diagnostics to {diag_path}")


if __name__ == "__main__":
    main()

