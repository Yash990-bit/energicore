"""Lag feature generation strictly anchored at the forecast origin (zero future leakage)."""

from __future__ import annotations

import pandas as pd


DEFAULT_LAGS: tuple[int, ...] = (1, 2, 3, 6, 12, 24, 48, 72, 168)


def build_lag_features(
    series: pd.Series,
    lags: list[int] | tuple[int, ...] = DEFAULT_LAGS,
    include_origin_value: bool = True,
) -> pd.DataFrame:
    """Build lag features from a chronologically ordered series at each origin timestamp t.

    - `origin_value` is `series[t]` (the latest observed value at forecast origin t).
    - `lag_k` is `series[t - k]` (strictly in the past relative to origin t).
    """
    if any(k <= 0 for k in lags):
        raise ValueError(f"All lag offsets must be positive integers, got {lags}.")

    cols: dict[str, pd.Series] = {}
    if include_origin_value:
        cols["origin_value"] = series.astype("float64")

    for k in sorted(set(lags)):
        cols[f"lag_{k}"] = series.shift(k).astype("float64")

    return pd.DataFrame(cols, index=series.index)
