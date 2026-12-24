import numpy as np
import pandas as pd


def to_numeric(series: pd.Series | None, index: pd.Index) -> pd.Series:
    if series is None:
        return pd.Series(np.nan, index=index)
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False), errors="coerce"
    ).reindex(index)


def is_yes_flag(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["yes", "y", "true", "1"])
    )


def get_col(df: pd.DataFrame, name: str | None) -> pd.Series | None:
    if not name or name not in df.columns:
        return None
    return df[name]
