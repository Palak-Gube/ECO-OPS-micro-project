"""
Phase 2 — Add building_age, intensities, SPS score + tier; save modeling-ready CSV.
Needs: outputs/cleaned.csv from phase 1.
Run:  python phase2_features.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import config


def percentile_rank(s: pd.Series) -> pd.Series:
    return s.astype(float).rank(pct=True, method="average") * 100


def add_engineered_columns(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["building_age"] = d["report_year"] - d["_year_built"]
    d["decade_built"] = (d["_year_built"] // 10) * 10
    d["log_GFA"] = np.log1p(d["GFA_best"].clip(lower=1))
    d["log_site_eui"] = np.log1p(d["_site_eui"].clip(lower=0))
    d["ghg_intensity"] = d["_ghg_total"] / d["GFA_best"].replace(0, np.nan)
    d["water_intensity"] = d["_water"] / d["GFA_best"].replace(0, np.nan)
    return d


def add_sps(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    eui_pct = percentile_rank(d["_site_eui"])
    d["sub_energy"] = (100 - eui_pct).clip(0, 100)

    g_pct = percentile_rank(d["ghg_intensity"])
    d["sub_emissions"] = (100 - g_pct).clip(0, 100)

    w = d["water_intensity"]
    if w.notna().sum() > 100:
        d["sub_water"] = (100 - percentile_rank(w)).clip(0, 100)
    else:
        d["sub_water"] = 50.0

    med = d.groupby("primary_type_clean")["ghg_intensity"].transform("median")
    ratio = d["ghg_intensity"] / med.replace(0, np.nan)
    ratio = ratio.replace([np.inf, -np.inf], np.nan).fillna(1.0)
    d["sub_policy"] = (100 - (ratio.clip(0, 3) / 3 * 100)).clip(0, 100)

    wts = np.array([0.40, 0.35, 0.15, 0.10])
    d["SPS_Score"] = (
        wts[0] * d["sub_energy"]
        + wts[1] * d["sub_emissions"]
        + wts[2] * d["sub_water"]
        + wts[3] * d["sub_policy"]
    )

    d["SPS_tier"] = pd.cut(
        d["SPS_Score"],
        bins=[-np.inf, 45, 70, np.inf],
        labels=["Low", "Medium", "High"],
    )
    return d


def main() -> None:
    if not config.CLEAN_CSV.exists():
        print("Run phase1_preprocess.py first.")
        sys.exit(1)
    df = pd.read_csv(config.CLEAN_CSV, low_memory=False)
    df = add_engineered_columns(df)
    df = add_sps(df)
    df.to_csv(config.FEATURES_CSV, index=False)
    print("Wrote:", config.FEATURES_CSV)
    print(df["SPS_Score"].describe())


if __name__ == "__main__":
    main()
