"""
Phase 4 — SHAP summary for the saved gradient boosting regressor (tree model).
Needs: outputs/best_regressor.joblib and with_features.csv
Run:  python phase4_shap.py
"""
from __future__ import annotations

import sys
import numpy as np

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap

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


def main() -> None:
    reg_path = config.OUTPUT_DIR / "best_regressor.joblib"
    if not reg_path.exists():
        print("Run phase3_train.py first.")
        sys.exit(1)
    if not config.FEATURES_CSV.exists():
        print("Missing features CSV.")
        sys.exit(1)

    pipe = joblib.load(reg_path)
    df = pd.read_csv(config.FEATURES_CSV, low_memory=False)
    cols = [c for c in FEATURE_NUM + FEATURE_CAT if c in df.columns]
    dm = df[cols + [TARGET_REG, TARGET_CLF, "_site_eui"]].dropna(
        subset=[TARGET_REG, "_site_eui", "GFA_best"]
    )
    X = dm[cols]

    n = min(1000, len(X))
    Xs = X.sample(n, random_state=config.RANDOM_STATE)

    prep = pipe.named_steps["prep"]
    model = pipe.named_steps["model"]
    Xt = prep.transform(Xs)
    names = prep.get_feature_names_out()

    try:
        if hasattr(Xt, "toarray"):
            Xt = Xt.toarray()
        Xt = np.asarray(Xt, dtype=float)
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(Xt)
    except Exception as e:
        print("TreeExplainer failed (best regressor may be linear).", e)
        sys.exit(0)

    out = config.OUTPUT_DIR
    plt.figure(figsize=(10, 8))
    shap.summary_plot(sv, Xt, feature_names=names, show=False)
    plt.tight_layout()
    p = out / "shap_summary_regressor.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    print("Wrote:", p)


if __name__ == "__main__":
    main()
