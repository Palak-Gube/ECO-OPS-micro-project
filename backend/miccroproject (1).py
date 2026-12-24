#!/usr/bin/env python
# coding: utf-8

# In[1]:


import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from xgboost import XGBRegressor


# In[2]:


RAW_PATH = r"C:\Users\asus\OneDrive\Desktop\ECO-OPS micro project\outputs\cleaned.csv"
OUT_DIR = Path("/content/eco_ops_artifacts")
OUT_DIR.mkdir(parents=True, exist_ok=True)

REFERENCE_YEAR = 2026
RANDOM_STATE = 42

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

RIDGE_ALPHAS = np.logspace(-8, 2.5, 42)
RIDGE_INNER_CV = 3



# In[3]:


def clean_numeric(df, col):
    return pd.to_numeric(df[col].astype(str).str.replace(",", "", regex=False), errors="coerce")

def build_features(df):
    work = df.copy()
    work["Property GFA - Self-Reported (ft²)"] = clean_numeric(work, "Property GFA - Self-Reported (ft²)")
    work["Occupancy"] = clean_numeric(work, "Occupancy")
    work["Year Built"] = clean_numeric(work, "Year Built")
    work["Site EUI (kBtu/ft²)"] = clean_numeric(work, "Site EUI (kBtu/ft²)")

    work["Building_Age"] = (REFERENCE_YEAR - work["Year Built"]).clip(lower=0)
    work["GFA_per_Year"] = work["Property GFA - Self-Reported (ft²)"] / (work["Building_Age"] + 1.0)

    for col in ENERGY_PROXY_NUMERIC:
        if col in work.columns:
            work[col] = clean_numeric(work, col)

    work = work.dropna(subset=[TARGET, "Property GFA - Self-Reported (ft²)"])
    return work


# In[4]:


def filter_type_outliers(df, low_q=0.01, high_q=0.99, min_group_size=80):
    tcol = "Primary Property Type - Portfolio Manager-Calculated"
    keep_mask = pd.Series(False, index=df.index)

    for _, idx in df.groupby(tcol).groups.items():
        part = pd.to_numeric(df.loc[idx, TARGET], errors="coerce")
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

    return df.loc[keep_mask].copy()


# In[5]:


def build_type_quantile_bounds(df):
    tcol = "Primary Property Type - Portfolio Manager-Calculated"
    bounds = {}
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





# In[6]:


def make_custom_preprocessor(num_cols, cat_cols, use_poly_for_num=False):
    if use_poly_for_num:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ])
    else:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


# In[7]:


def model_pipeline_custom(model, num_cols, cat_cols, use_poly_for_num=False):
    return Pipeline([
        ("prep", make_custom_preprocessor(num_cols, cat_cols, use_poly_for_num)),
        ("model", model),
    ])

def evaluate(name, pipe, x_test, y_test):
    pred = pipe.predict(x_test)
    mae = float(mean_absolute_error(y_test, pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    r2 = float(r2_score(y_test, pred))
    print(f"{name:16s} | R2={r2:.4f} | MAE={mae:.3f} | RMSE={rmse:.3f}")
    return {"model": name, "r2": r2, "mae": mae, "rmse": rmse}, pred



# In[8]:


def quality_gate_models(metrics, min_r2=0.20, max_rmse_multiplier=6.0):
    best_rmse = min(float(m["rmse"]) for m in metrics)
    keep, drop = [], []
    for m in metrics:
        name, r2, rmse = str(m["model"]), float(m["r2"]), float(m["rmse"])
        if r2 >= min_r2 and rmse <= best_rmse * max_rmse_multiplier:
            keep.append(name)
        else:
            drop.append(name)
    if not keep:
        best_model = min(metrics, key=lambda x: float(x["rmse"]))["model"]
        keep = [str(best_model)]
        drop = [str(m["model"]) for m in metrics if str(m["model"]) != str(best_model)]
    return keep, drop





# In[9]:


def inverse_rmse_weights(metrics):
    inv = {}
    for m in metrics:
        rmse = max(float(m["rmse"]), 1e-8)
        inv[str(m["model"])] = 1.0 / rmse
    total = sum(inv.values())
    return {k: float(v / total) for k, v in inv.items()}

def diversity_adjusted_weights(base_weights, pred_corr):
    factors = {}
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

def model_importance_map(pipe):
    prep = pipe.named_steps["prep"]
    model = pipe.named_steps["model"]
    names = list(prep.get_feature_names_out())
    vals = np.zeros(len(names), dtype=float)

    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        vals = np.abs(np.asarray(model.coef_, dtype=float).ravel())
    else:
        return {}

    n = min(len(names), len(vals))
    names, vals = names[:n], vals[:n]
    total = float(np.sum(np.abs(vals)))
    if total <= 0:
        return {k: 0.0 for k in names}
    return {k: float(v / total) for k, v in zip(names, vals)}


# In[10]:


def top_n(d, n=15):
    return [{"feature": k, "importance": float(v)} for k, v in sorted(d.items(), key=lambda x: x[1], reverse=True)[:n]]

def office_school_probe(xgb, rf, ridge, gfa=45000.0, occ=85.0, year_built=1978, borough="BROOKLYN"):
    age = max(0, REFERENCE_YEAR - year_built)
    gfa_per_year = gfa / (age + 1.0)
    proxy_nan = {c: np.nan for c in ENERGY_PROXY_NUMERIC}

    def row(p_type):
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
    out = {}
    for name, pipe in [("xgboost", xgb), ("random_forest", rf), ("ridge", ridge)]:
        o = float(pipe.predict(office)[0])
        s = float(pipe.predict(school)[0])
        out[name] = {"office": o, "school": s, "abs_diff": abs(o - s)}
    return out






# In[11]:


df = pd.read_csv(RAW_PATH, engine='python', on_bad_lines='skip')
for c in RAW_FEATURES + [TARGET]:
    if c not in df.columns:
        raise KeyError(f"Missing required column: {c}")
missing_proxy = [c for c in ENERGY_PROXY_NUMERIC if c not in df.columns]
if missing_proxy:
    raise KeyError(f"Missing energy proxy columns: {missing_proxy}")

df = build_features(df)
before_n = len(df)
df = filter_type_outliers(df, low_q=0.01, high_q=0.99, min_group_size=80)
print(f"Rows after type outlier filter: {len(df)} (removed {before_n - len(df)})")

type_bounds = build_type_quantile_bounds(df)

X = df[FEATURES]
y = df[TARGET].astype(float)
# Keep raw y for training: clipping y alone breaks linear alignment with WN Site EUI etc.
y_lo = float(y.quantile(0.005))
y_hi = float(y.quantile(0.995))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)


# In[ ]:


# ==============================
# 4) TRAIN MODELS (DIVERSE)
# ==============================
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
cat_cols = ["Borough", "Primary Property Type - Portfolio Manager-Calculated"]

xgb = model_pipeline_custom(
    XGBRegressor(
        n_estimators=400,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.85,
        random_state=RANDOM_STATE,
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
        random_state=RANDOM_STATE,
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

xgb.fit(X_train, y_train)
rf.fit(X_train, y_train)
ridge.fit(X_train, y_train)



# In[ ]:


# 5) EVALUATE + ENSEMBLE
# ==============================
m_xgb, p_xgb = evaluate("xgboost", xgb, X_test, y_test)
m_rf, p_rf = evaluate("random_forest", rf, X_test, y_test)
m_ridge, p_ridge = evaluate("ridge", ridge, X_test, y_test)

metrics = [m_xgb, m_rf, m_ridge]
preds = {"xgboost": p_xgb, "random_forest": p_rf, "ridge": p_ridge}

active_models, dropped_models = quality_gate_models(metrics, min_r2=0.20, max_rmse_multiplier=6.0)
active_metrics = [m for m in metrics if m["model"] in active_models]
base_weights = inverse_rmse_weights(active_metrics)

pred_df = pd.DataFrame(preds)
pred_corr = pred_df.corr().fillna(0.0)
weights_active = diversity_adjusted_weights(base_weights, pred_corr)

weights_full = {k: 0.0 for k in preds}
weights_full.update(weights_active)

print("Base weights:", base_weights)
print("Active models:", active_models)
print("Dropped models:", dropped_models)
print("Prediction correlation:\n", pred_corr.round(4))
print("Diversity-adjusted weights:", weights_full)

ensemble_pred = np.zeros_like(p_xgb, dtype=float)
for m in active_models:
    ensemble_pred += float(weights_full[m]) * preds[m]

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




# In[ ]:


xgb_imp = model_importance_map(xgb)
rf_imp = model_importance_map(rf)
ridge_imp = model_importance_map(ridge)

diagnostics = {
    "top_features": {
        "xgboost": top_n(xgb_imp, 15),
        "random_forest": top_n(rf_imp, 15),
        "ridge": top_n(ridge_imp, 15),
    },
    "office_vs_school_probe": office_school_probe(xgb, rf, ridge),
    "prediction_correlation": pred_corr.to_dict(),
    "active_models": active_models,
    "dropped_models": dropped_models,
}


# In[ ]:


bundle = {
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
        "ensemble_weights": weights_full,
        "ensemble_base_weights": base_weights,
        "prediction_correlation": pred_corr.to_dict(),
        "target_bounds": {"min": float(y_lo), "max": float(y_hi)},
        "type_quantile_bounds": type_bounds,
        "best_model_by_rmse": str(min(metrics, key=lambda x: float(x["rmse"]))["model"]),
        "best_single_model_by_rmse": str(best_single["model"]),
        "use_weighted_ensemble": bool(use_weighted_ensemble),
        "active_models": active_models,
        "dropped_models": dropped_models,
        "diagnostics": diagnostics,
    },
}

joblib.dump(bundle, OUT_DIR / "models_bundle.pkl")

with open(OUT_DIR / "model_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

with open(OUT_DIR / "model_diagnostics.json", "w", encoding="utf-8") as f:
    json.dump(diagnostics, f, indent=2)

print("\nSaved files:")
print(OUT_DIR / "models_bundle.pkl")
print(OUT_DIR / "model_metrics.json")
print(OUT_DIR / "model_diagnostics.json")

# Optional download in Colab:
# from google.colab import files
# files.download(str(OUT_DIR / "models_bundle.pkl"))
# files.download(str(OUT_DIR / "model_metrics.json"))
# files.download(str(OUT_DIR / "model_diagnostics.json"))










# In[ ]:


import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

sns.set(style="darkgrid")

# If df is not in memory, uncomment and set your path:
# RAW_PATH = "/content/NYC_Building_Energy_and_Water_Data_Disclosure_for_Local_Law_84_2023_to_Present_(Data_for_Calendar_Year_2022-Present)_20260405 (1).csv"
# df = pd.read_csv(RAW_PATH, low_memory=False)

# -------- Required columns --------
req_cols = [
    "Site EUI (kBtu/ft²)",
    "Property GFA - Self-Reported (ft²)",
    "Total (Location-Based) GHG Emissions (Metric Tons CO2e)",
    "Year Built",
    "Occupancy",
    "Borough",
    "Primary Property Type - Portfolio Manager-Calculated",
]

missing = [c for c in req_cols if c not in df.columns]
if missing:
    raise KeyError(f"Missing required columns for plots: {missing}")

plot_df = df[req_cols].copy()

# -------- Numeric cleaning --------
num_cols = [
    "Site EUI (kBtu/ft²)",
    "Property GFA - Self-Reported (ft²)",
    "Total (Location-Based) GHG Emissions (Metric Tons CO2e)",
    "Year Built",
    "Occupancy",
]
for c in num_cols:
    plot_df[c] = pd.to_numeric(
        plot_df[c].astype(str).str.replace(",", "", regex=False),
        errors="coerce"
    )



# In[ ]:


# -------- Feature engineering for plotting --------
plot_df["Building_Age"] = (2026 - plot_df["Year Built"]).clip(lower=0)
plot_df["Carbon_Intensity"] = (
    plot_df["Total (Location-Based) GHG Emissions (Metric Tons CO2e)"] /
    plot_df["Property GFA - Self-Reported (ft²)"].replace(0, np.nan)
)

# Remove invalid rows
plot_df = plot_df.dropna(subset=["Site EUI (kBtu/ft²)", "Property GFA - Self-Reported (ft²)"])
plot_df = plot_df[plot_df["Property GFA - Self-Reported (ft²)"] > 0]

# Robust clipping (avoid giant outlier domination)
for c in ["Site EUI (kBtu/ft²)", "Carbon_Intensity", "Property GFA - Self-Reported (ft²)"]:
    lo, hi = plot_df[c].quantile([0.01, 0.99])
    plot_df[c] = plot_df[c].clip(lower=lo, upper=hi)

print("Plot Data Shape:", plot_df.shape)



# In[ ]:


# 1) HISTOGRAMS
# ==============================
fig, axes = plt.subplots(1, 3, figsize=(20, 5))

sns.histplot(
    plot_df["Site EUI (kBtu/ft²)"],
    kde=True, bins=40, color="#00cc66", ax=axes[0]
)
axes[0].set_title("Distribution: Site EUI")
axes[0].set_xlabel("Site EUI (kBtu/ft²)")

sns.histplot(
    plot_df["Carbon_Intensity"].dropna(),
    kde=True, bins=40, color="#22c55e", ax=axes[1]
)
axes[1].set_title("Distribution: Carbon Intensity")
axes[1].set_xlabel("tCO2e per ft²")

sns.histplot(
    np.log1p(plot_df["Property GFA - Self-Reported (ft²)"]),
    kde=True, bins=40, color="#60a5fa", ax=axes[2]
)
axes[2].set_title("Distribution: log(1 + GFA)")
axes[2].set_xlabel("log1p(Property GFA)")

plt.tight_layout()
plt.show()





# In[ ]:


# 3) BONUS: Property Type Boxplot for EUI
# ==============================
top_types = (
    plot_df["Primary Property Type - Portfolio Manager-Calculated"]
    .value_counts()
    .head(10)
    .index
)
box_df = plot_df[
    plot_df["Primary Property Type - Portfolio Manager-Calculated"].isin(top_types)
].copy()

plt.figure(figsize=(14, 6))
sns.boxplot(
    data=box_df,
    x="Primary Property Type - Portfolio Manager-Calculated",
    y="Site EUI (kBtu/ft²)"
)
plt.xticks(rotation=45, ha="right")
plt.title("Site EUI by Top 10 Property Types")
plt.tight_layout()
plt.show()


# In[ ]:


# 2) HEATMAP (Correlation Matrix)
# ==============================
corr_cols = [
    "Site EUI (kBtu/ft²)",
    "Property GFA - Self-Reported (ft²)",
    "Total (Location-Based) GHG Emissions (Metric Tons CO2e)",
    "Occupancy",
    "Year Built",
    "Building_Age",
    "Carbon_Intensity",
]
corr_df = plot_df[corr_cols].copy()
corr_df = corr_df.fillna(corr_df.median(numeric_only=True))

corr = corr_df.corr()

plt.figure(figsize=(10, 8))
sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    square=True,
    linewidths=0.5
)
plt.title("Correlation Heatmap (Core ECO-OPS Features)")
plt.tight_layout()
plt.show()

