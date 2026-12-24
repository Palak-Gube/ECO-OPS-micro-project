"""
Phase 1 — Load raw LL84 CSV, clean rows, derive GFA_best, save cleaned table.
Run:  python phase1_preprocess.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import config
from utils_io import get_col, is_yes_flag, to_numeric


def load_raw() -> pd.DataFrame:
    path = config.RAW_CSV
    if not path.exists():
        print(f"Missing file: {path}")
        print("Put your CSV there or set config.RAW_CSV.")
        sys.exit(1)
    return pd.read_csv(path, low_memory=False)


def preprocess(df: pd.DataFrame, col: dict) -> pd.DataFrame:
    df = df.copy()
    c = col

    idx = df.index
    site_eui = to_numeric(get_col(df, c["site_eui"]), idx)
    wn_eui = to_numeric(get_col(df, c["wn_site_eui"]), idx)
    src_eui = to_numeric(get_col(df, c["source_eui"]), idx)
    es = to_numeric(get_col(df, c["energy_star"]), idx)
    yb = to_numeric(get_col(df, c["year_built"]), idx)
    occ = to_numeric(get_col(df, c["occupancy"]), idx)
    n_bld = to_numeric(get_col(df, c["num_buildings"]), idx)
    gfa_l = to_numeric(get_col(df, c["gfa_largest"]), idx)
    gfa_c = to_numeric(get_col(df, c["gfa_calculated"]), idx)
    gfa_s = to_numeric(get_col(df, c["gfa_self"]), idx)
    water = to_numeric(get_col(df, c["water_total"]), idx)
    ghg_t = to_numeric(get_col(df, c["total_ghg"]), idx)
    ghg_d = to_numeric(get_col(df, c["direct_ghg"]), idx)
    ghg_i = to_numeric(get_col(df, c["indirect_ghg"]), idx)
    lat = to_numeric(get_col(df, c["latitude"]), idx)
    lon = to_numeric(get_col(df, c["longitude"]), idx)

    df["_site_eui"] = site_eui
    df["_wn_site_eui"] = wn_eui
    df["_source_eui"] = src_eui
    df["_energy_star"] = es
    df["_year_built"] = yb
    df["_occupancy"] = occ
    df["_num_buildings"] = n_bld
    df["_water"] = water
    df["_ghg_total"] = ghg_t
    df["_ghg_direct"] = ghg_d
    df["_ghg_indirect"] = ghg_i
    df["_lat"] = lat
    df["_lon"] = lon

    df["GFA_best"] = gfa_l
    if gfa_c is not None:
        m = df["GFA_best"].isna() & gfa_c.notna()
        df.loc[m, "GFA_best"] = gfa_c[m]
    if gfa_s is not None:
        m = df["GFA_best"].isna() & gfa_s.notna()
        df.loc[m, "GFA_best"] = gfa_s[m]

    bad = pd.Series(False, index=df.index)
    for key in (
        "meter_gap",
        "meter_overlap",
        "less_12m",
        "missing_meters",
        "zero_gfa",
    ):
        s = get_col(df, c.get(key))
        if s is not None:
            bad |= is_yes_flag(s)

    elec = get_col(df, c.get("est_elec"))
    gas = get_col(df, c.get("est_gas"))
    if elec is not None and gas is not None:
        both_est = is_yes_flag(elec) & is_yes_flag(gas)
    else:
        both_est = pd.Series(False, index=df.index)

    df = df.loc[~bad & ~both_est].copy()

    df = df[df["GFA_best"].notna() & (df["GFA_best"] > 0)]
    df = df[(df["_site_eui"].isna()) | (df["_site_eui"] >= 0)]
    df = df[(df["_occupancy"].isna()) | (df["_occupancy"] > 0)]
    df = df[(df["_year_built"].isna()) | (df["_year_built"] >= 1800)]

    if df["_water"].notna().any():
        hi = df["_water"].quantile(0.999)
        df.loc[df["_water"] > hi, "_water"] = np.nan

    cy = get_col(df, c.get("calendar_year"))
    if cy is not None:
        df["report_year"] = to_numeric(cy, df.index)
    else:
        df["report_year"] = np.nan

    pt = get_col(df, c.get("primary_type"))
    df["primary_type_clean"] = (
        pt.astype(str).str.strip() if pt is not None else "Unknown"
    )

    br = get_col(df, c.get("borough"))
    df["borough"] = br.astype(str) if br is not None else "Unknown"

    return df


def main() -> None:
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    print("Raw shape:", raw.shape)
    clean = preprocess(raw, config.COLUMNS)
    print("Clean shape:", clean.shape)
    clean.to_csv(config.CLEAN_CSV, index=False)
    print("Wrote:", config.CLEAN_CSV)


if __name__ == "__main__":
    main()
