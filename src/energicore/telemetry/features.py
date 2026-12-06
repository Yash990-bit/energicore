"""Phase 9.4 Leakage-safe workload-aware feature engineering for facility telemetry."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energicore.features.calendar_features import build_calendar_features

WORKLOAD_LAGS = (1, 2, 3, 6, 12, 24, 48, 168)
WORKLOAD_ROLLING_WINDOWS = (6, 24, 168)


def compute_safe_pue(
    facility_power_kw: pd.Series,
    it_power_kw: pd.Series,
    reject_zero_denominator: bool = True,
) -> pd.Series:
    """Compute physical PUE = facility_power_kw / it_power_kw with zero-denominator guard."""
    it_vals = pd.to_numeric(it_power_kw, errors="coerce").to_numpy(dtype=np.float64)
    fac_vals = pd.to_numeric(facility_power_kw, errors="coerce").to_numpy(dtype=np.float64)
    zero_or_neg = np.isfinite(it_vals) & (it_vals <= 1e-9)
    if reject_zero_denominator and zero_or_neg.any():
        raise ValueError(
            f"Cannot compute PUE: found {int(zero_or_neg.sum())} rows with it_power_kw <= 0."
        )
    out = np.full_like(fac_vals, np.nan, dtype=np.float64)
    valid = np.isfinite(fac_vals) & np.isfinite(it_vals) & (it_vals > 1e-9)
    out[valid] = fac_vals[valid] / it_vals[valid]
    return pd.Series(out, index=facility_power_kw.index, name="pue_computed")


def build_telemetry_origin_features(
    history_df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    target_col: str = "facility_power_kw",
) -> pd.DataFrame:
    """Build strictly causal features available at each origin timestamp `t` (no future data)."""
    work = history_df.sort_values(timestamp_col).copy()
    work[timestamp_col] = pd.to_datetime(work[timestamp_col])
    work = work.set_index(timestamp_col)

    feats = pd.DataFrame(index=work.index)
    # Direct origin-time observed telemetry (strictly at t <= origin)
    direct_cols = [
        target_col,
        "it_power_kw",
        "cooling_power_kw",
        "cpu_utilization",
        "gpu_utilization",
        "active_jobs",
        "ambient_temperature_c",
        "humidity_percent",
        "pue",
    ]
    for col in direct_cols:
        if col in work.columns:
            feats[col] = pd.to_numeric(work[col], errors="coerce")

    if "it_power_kw" in work.columns and target_col in work.columns:
        feats["pue_computed"] = compute_safe_pue(work[target_col], work["it_power_kw"], reject_zero_denominator=False)

    # Causal target lags
    y = pd.to_numeric(work[target_col], errors="coerce")
    for lag in WORKLOAD_LAGS:
        feats[f"power_lag_{lag}h"] = y.shift(lag)

    # Causal rolling stats up to origin t
    for w in WORKLOAD_ROLLING_WINDOWS:
        roll = y.rolling(window=w, min_periods=max(2, w // 2))
        feats[f"power_roll_mean_{w}h"] = roll.mean()
        feats[f"power_roll_std_{w}h"] = roll.std(ddof=0)
        feats[f"power_roll_max_{w}h"] = roll.max()

    # Workload transition indicators (causal first differences at origin t)
    for wcol in ["cpu_utilization", "gpu_utilization", "active_jobs", "it_power_kw"]:
        if wcol in work.columns:
            s = pd.to_numeric(work[wcol], errors="coerce")
            feats[f"{wcol}_delta_1h"] = s - s.shift(1)
            feats[f"{wcol}_roll_mean_6h"] = s.rolling(window=6, min_periods=2).mean()

    return feats


def build_telemetry_horizon_dataset(
    df: pd.DataFrame,
    horizon: int,
    timestamp_col: str = "timestamp",
    target_col: str = "facility_power_kw",
) -> tuple[pd.DataFrame, pd.Series, pd.DatetimeIndex]:
    """Construct supervised (X, y, target_timestamps) for `horizon` hours ahead without leakage."""
    origin_feats = build_telemetry_origin_features(df, timestamp_col=timestamp_col, target_col=target_col)
    target_series = pd.to_numeric(df.set_index(timestamp_col)[target_col], errors="coerce").sort_index()

    target_ts = origin_feats.index + pd.Timedelta(hours=horizon)
    cal = build_calendar_features(target_ts, include_cyclical=True, include_annual_cyclical=False)
    cal.index = origin_feats.index

    X = pd.concat([origin_feats, cal], axis=1)
    y = target_series.reindex(target_ts)
    y.index = origin_feats.index

    valid = X.notna().all(axis=1) & y.notna()
    return X.loc[valid], y.loc[valid], target_ts[valid.to_numpy()]
