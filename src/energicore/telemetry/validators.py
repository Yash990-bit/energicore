"""Strict and permissive telemetry validation without silent clipping or unit guessing."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from energicore.telemetry.schemas import SUPPORTED_POWER_UNITS

RANGE_BOUNDS: dict[str, tuple[float, float]] = {
    "cpu_utilization": (0.0, 100.0),
    "gpu_utilization": (0.0, 100.0),
    "humidity_percent": (0.0, 100.0),
    "ambient_temperature_c": (-60.0, 70.0),
    "active_jobs": (0.0, float("inf")),
    "it_power_kw": (0.0, float("inf")),
    "cooling_power_kw": (0.0, float("inf")),
    "facility_power_kw": (0.0, float("inf")),
    "pue": (1.0, 10.0),
    "grid_load_mw": (0.0, float("inf")),
}


def validate_telemetry_dataframe(
    df: pd.DataFrame,
    required_columns: tuple[str, ...] = ("timestamp", "facility_id", "facility_power_kw"),
    expected_power_unit: str = "kW",
    declared_power_unit: str | None = None,
    mode: str = "strict",
    allow_multi_facility: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[str], list[str]]:
    """Validate telemetry rows in strict or permissive mode.

    Rejects invalid values instead of silently clipping them.
    """
    if mode not in {"strict", "permissive"}:
        raise ValueError(f"Unsupported validation mode {mode!r}; expected 'strict' or 'permissive'.")
    if expected_power_unit not in SUPPORTED_POWER_UNITS:
        raise ValueError(f"Unsupported expected_power_unit: {expected_power_unit!r}")
    if declared_power_unit is None:
        raise ValueError("Power unit must be explicitly declared (never silently inferred).")
    if declared_power_unit != expected_power_unit:
        raise ValueError(
            f"Unit mismatch: declared {declared_power_unit!r}, expected {expected_power_unit!r}."
        )
    if df is None or df.empty:
        raise ValueError("Telemetry input DataFrame is empty.")

    missing_cols = [c for c in required_columns if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Telemetry input missing required columns: {missing_cols}")

    if "facility_id" in df.columns and not allow_multi_facility:
        unique_facs = df["facility_id"].dropna().astype(str).unique()
        if len(unique_facs) > 1:
            raise ValueError(
                f"Refusing to silently merge unrelated facility_ids: {list(unique_facs)}."
            )

    warnings: list[str] = []
    errors: list[str] = []
    rejected_rows: list[dict[str, Any]] = []
    valid_mask = pd.Series(True, index=df.index)

    # Timestamp check
    parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce")
    bad_ts = parsed_ts.isna()
    if bad_ts.any():
        msg = f"{int(bad_ts.sum())} rows have invalid/unparseable timestamps."
        errors.append(msg)
        valid_mask &= ~bad_ts

    # Numeric finite & physical range checks (no silent clipping!)
    for col, (lo, hi) in RANGE_BOUNDS.items():
        if col not in df.columns:
            continue
        series_raw = df[col]
        num = pd.to_numeric(series_raw, errors="coerce")
        non_null_orig = series_raw.notna()
        bad_parse = non_null_orig & num.isna()
        non_finite = num.notna() & (~np.isfinite(num.to_numpy(dtype=np.float64)))
        out_of_range = num.notna() & ((num < lo) | (num > hi))
        col_bad = bad_parse | non_finite | out_of_range
        if col_bad.any():
            msg = f"Column {col!r} has {int(col_bad.sum())} invalid/out-of-range values (bounds [{lo}, {hi}])."
            errors.append(msg)
            valid_mask &= ~col_bad

    if (~valid_mask).any():
        if mode == "strict":
            raise ValueError("; ".join(errors))
        bad_df = df.loc[~valid_mask].copy()
        rejected_rows = bad_df.to_dict(orient="records")
        warnings.append(f"Permissive mode quarantined {len(rejected_rows)} invalid records.")

    accepted = df.loc[valid_mask].copy()
    return accepted, rejected_rows, warnings, errors
