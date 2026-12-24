"""
Phase 3 — Train regression (SPS_Score) and classification (SPS_tier); save models + metrics.
Needs: outputs/with_features.csv from phase 2.
Run:  python phase3_train.py
"""
from __future__ import annotations

import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config

FEATURE_NUM = [
    "GFA_best",
    "building_age",
    "decade_built",
    "_num_buildings",
    "_occupancy",
    "_lat",
    "_lon",
    "log_GFA",
]
FEATURE_CAT = ["primary_type_clean", "borough"]
TARGET_REG = "SPS_Score"
TARGET_CLF = "SPS_tier"


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num = [c for c in FEATURE_NUM if c in X.columns]
    cat = [c for c in FEATURE_CAT if c in X.columns]
    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", max_categories=30),
            ),
        ]
    )
    return ColumnTransformer(
        [("num", numeric_pipe, num), ("cat", categorical_pipe, cat)]
    )


def main() -> None:
    if not config.FEATURES_CSV.exists():
        print("Run phase2_features.py first.")
        sys.exit(1)

    df = pd.read_csv(config.FEATURES_CSV, low_memory=False)
    use = [c for c in FEATURE_NUM + FEATURE_CAT + [TARGET_REG, TARGET_CLF, "_site_eui"] if c in df.columns]
    dm = df[use].dropna(subset=[TARGET_REG, "_site_eui", "GFA_best"])

    X = dm[[c for c in FEATURE_NUM + FEATURE_CAT if c in dm.columns]]
    y_reg = dm[TARGET_REG].astype(float)
    y_clf = dm[TARGET_CLF].astype(str)

    X_train, X_test, y_reg_tr, y_reg_te, y_clf_tr, y_clf_te = train_test_split(
        X,
        y_reg,
        y_clf,
        test_size=0.2,
        random_state=config.RANDOM_STATE,
        stratify=y_clf,
    )

    preprocess = build_preprocessor(X_train)

    reg_results = []
    reg_models = {
        "ridge": Ridge(alpha=3.0, random_state=config.RANDOM_STATE),
        "random_forest": RandomForestRegressor(
            n_estimators=120,
            max_depth=18,
            min_samples_leaf=2,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            random_state=config.RANDOM_STATE
        ),
    }

    best_reg = None
    best_r2 = -np.inf
    for name, model in reg_models.items():
        pipe = Pipeline([("prep", preprocess), ("model", model)])
        pipe.fit(X_train, y_reg_tr)
        pred = pipe.predict(X_test)
        mae = mean_absolute_error(y_reg_te, pred)
        rmse = float(np.sqrt(mean_squared_error(y_reg_te, pred)))
        r2 = r2_score(y_reg_te, pred)
        reg_results.append({"model": name, "r2": r2, "mae": mae, "rmse": rmse})
        print(f"[reg] {name:18s} R²={r2:.4f} MAE={mae:.3f} RMSE={rmse:.3f}")
        if r2 > best_r2:
            best_r2 = r2
            best_reg = pipe

    clf_results = []
    clf_models = {
        "logistic": LogisticRegression(max_iter=200, random_state=config.RANDOM_STATE),
        "random_forest": RandomForestClassifier(
            n_estimators=120,
            max_depth=18,
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            random_state=config.RANDOM_STATE
        ),
    }

    best_clf = None
    best_acc = -1.0
    for name, model in clf_models.items():
        prep = build_preprocessor(X_train)
        pipe = Pipeline([("prep", prep), ("model", model)])
        pipe.fit(X_train, y_clf_tr)
        pred = pipe.predict(X_test)
        acc = accuracy_score(y_clf_te, pred)
        f1w = f1_score(y_clf_te, pred, average="weighted")
        f1m = f1_score(y_clf_te, pred, average="macro")
        clf_results.append(
            {"model": name, "accuracy": acc, "f1_weighted": f1w, "f1_macro": f1m}
        )
        print(
            f"[clf] {name:18s} Acc={acc:.4f} F1w={f1w:.4f} F1macro={f1m:.4f}"
        )
        if acc > best_acc:
            best_acc = acc
            best_clf = pipe

    out = config.OUTPUT_DIR
    joblib.dump(best_reg, out / "best_regressor.joblib")
    joblib.dump(best_clf, out / "best_classifier.joblib")
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"regression": reg_results, "classification": clf_results}, f, indent=2)
    print("Saved:", out / "best_regressor.joblib", out / "best_classifier.joblib")


if __name__ == "__main__":
    main()
