"""Validation, normalization, timezone/DST handling, and explicit resampling for external series."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from energicore.data.external.base import CANONICAL_COLUMNS


def resample_to_hourly(
    df: pd.DataFrame,
    timestamp_col: str,
    value_col: str,
    method: str = "mean",
) -> pd.DataFrame:
    """Explicitly resample sub-hourly observations to 1h without silent interpolation.

    Use method='mean' for power (MW, kW) and method='sum' for energy intervals (kWh).
    """
    if method not in {"mean", "sum"}:
        raise ValueError(f"Unsupported resampling method {method!r}; expected 'mean' or 'sum'.")
    work = df[[timestamp_col, value_col]].copy()
    work[timestamp_col] = pd.to_datetime(work[timestamp_col], utc=True).dt.tz_convert(None)
    work[value_col] = pd.to_numeric(work[value_col], errors="coerce")
    work = work.set_index(timestamp_col).sort_index()
    if method == "mean":
        out = work.resample("1h").mean()
    else:
        out = work.resample("1h").sum(min_count=1)
    return out.reset_index()


def normalize_hourly_series(
    df: pd.DataFrame,
    timestamp_col: str,
    value_col: str,
    series_id: str,
    unit: str,
    source: str,
    allow_negative: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Normalize a raw hourly series into canonical UTC-naive schema without silent interpolation."""
    cleaning_ops: list[str] = []
    work = df[[timestamp_col, value_col]].copy()

    # Parse timestamps explicitly in UTC and convert to tz-naive UTC
    parsed_ts = pd.to_datetime(work[timestamp_col], utc=True, errors="coerce")
    invalid_ts_count = int(parsed_ts.isna().sum())
    if invalid_ts_count > 0:
        cleaning_ops.append(f"dropped_{invalid_ts_count}_unparseable_timestamps")
        work = work.loc[parsed_ts.notna()].copy()
        parsed_ts = parsed_ts.loc[parsed_ts.notna()]

    work["timestamp"] = parsed_ts.dt.tz_convert(None)
    cleaning_ops.append("normalized_timestamps_to_utc_naive")

    raw_vals = pd.to_numeric(work[value_col], errors="coerce")
    non_finite_mask = ~np.isfinite(raw_vals.to_numpy(dtype=np.float64))
    invalid_value_count = int(non_finite_mask.sum())
    work["demand"] = raw_vals.where(~non_finite_mask, np.nan)

    if not allow_negative:
        neg_mask = work["demand"] < 0
        neg_count = int(neg_mask.sum())
        if neg_count > 0:
            work.loc[neg_mask, "demand"] = np.nan
            invalid_value_count += neg_count
            cleaning_ops.append(f"masked_{neg_count}_negative_demand_values_as_nan")

    # Sort and handle duplicate timestamps deterministically
    work = work.sort_values("timestamp")
    dup_count = int(work["timestamp"].duplicated(keep="first").sum())
    if dup_count > 0:
        work = work.drop_duplicates(subset=["timestamp"], keep="first")
        cleaning_ops.append(f"deduplicated_{dup_count}_duplicate_timestamps_keep_first")

    # Reindex to continuous hourly grid to expose missing timestamps explicitly (no interpolation!)
    if not work.empty:
        full_idx = pd.date_range(work["timestamp"].min(), work["timestamp"].max(), freq="1h")
        missing_ts_count = int(len(full_idx) - len(work))
        if missing_ts_count > 0:
            work = work.set_index("timestamp").reindex(full_idx).rename_axis("timestamp").reset_index()
            cleaning_ops.append(f"exposed_{missing_ts_count}_missing_hourly_timestamps_as_nan")
    else:
        missing_ts_count = 0

    canonical = pd.DataFrame(
        {
            "timestamp": work["timestamp"],
            "series_id": series_id,
            "demand": work["demand"].astype(np.float64),
            "frequency": "1h",
            "unit": unit,
            "source": source,
        }
    )[CANONICAL_COLUMNS].reset_index(drop=True)

    missing_value_count = int(canonical["demand"].isna().sum())
    stats = {
        "n_observations": int(len(canonical)),
        "n_finite_observations": int(canonical["demand"].notna().sum()),
        "missing_value_count": missing_value_count,
        "missing_timestamp_count": missing_ts_count,
        "duplicate_count": dup_count,
        "invalid_value_count": invalid_value_count,
        "cleaning_operations": cleaning_ops,
    }
    return canonical, stats


def validate_canonical_dataset(
    df: pd.DataFrame,
    expected_frequency: str = "1h",
    expected_unit: str | None = None,
    allow_negative: bool = False,
) -> dict[str, Any]:
    """Validate canonical schema invariants and return a structured quality report."""
    missing_cols = [c for c in CANONICAL_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Canonical dataset missing required columns: {missing_cols}")

    if df.empty:
        raise ValueError("Canonical dataset is empty.")

    ts = pd.to_datetime(df["timestamp"])
    if not ts.is_monotonic_increasing:
        raise ValueError("Canonical dataset timestamps must be strictly monotonic increasing.")
    if ts.duplicated().any():
        raise ValueError("Canonical dataset contains duplicate timestamps.")

    if expected_unit is not None and not (df["unit"] == expected_unit).all():
        raise ValueError(f"Unit mismatch: expected all rows to have unit={expected_unit!r}.")
    if not (df["frequency"] == expected_frequency).all():
        raise ValueError(f"Frequency mismatch: expected {expected_frequency!r}.")

    demand = df["demand"].to_numpy(dtype=np.float64)
    finite_mask = np.isfinite(demand)
    neg_count = int(np.sum(demand[finite_mask] < 0))
    if not allow_negative and neg_count > 0:
        raise ValueError(f"Found {neg_count} negative finite demand values with allow_negative=False.")

    diffs = ts.diff().dropna()
    gap_count = int((diffs != pd.Timedelta(expected_frequency)).sum())

    return {
        "valid": True,
        "n_rows": int(len(df)),
        "n_finite": int(finite_mask.sum()),
        "n_missing": int((~finite_mask).sum()),
        "missing_pct": round(float((~finite_mask).mean() * 100.0), 4),
        "n_negative": neg_count,
        "timestamp_gap_count": gap_count,
        "start": str(ts.min()),
        "end": str(ts.max()),
    }
