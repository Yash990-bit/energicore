"""Transparent, reproducible data cleaning and anomaly flagging for EnergiCore."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from energicore.data.validation import compute_leading_zero_counts
from energicore.utils.logging_config import get_logger

logger = get_logger("data.cleaning")


@dataclass
class CleaningResult:
    """Outputs and audit trail from the data cleaning stage."""

    cleaned_df: pd.DataFrame
    leading_zero_mask: pd.DataFrame
    outlier_mask: pd.DataFrame
    summary: dict[str, Any]


def detect_outliers_iqr_and_rolling(
    values_df: pd.DataFrame,
    leading_zero_mask: pd.DataFrame | None = None,
    iqr_multiplier: float = 3.0,
    rolling_window_steps: int = 96,
    rolling_z_threshold: float = 5.0,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Flag suspicious spikes using per-consumer IQR and rolling median deviation.

    Outliers are flagged rather than deleted because electricity demand naturally
    exhibits legitimate peaks. Leading-zero onboarding periods are excluded from
    baseline quantile/rolling estimation.
    """
    active_df = values_df.mask(leading_zero_mask) if leading_zero_mask is not None else values_df

    # 1. Per-consumer IQR upper fence (computed on active observations)
    q1 = active_df.quantile(0.25, axis=0)
    q3 = active_df.quantile(0.75, axis=0)
    iqr = (q3 - q1).replace(0.0, np.nan)
    upper_fence = q3 + iqr_multiplier * iqr
    lower_fence = q1 - iqr_multiplier * iqr
    iqr_outliers = active_df.gt(upper_fence, axis=1) | active_df.lt(lower_fence, axis=1)
    iqr_outliers = iqr_outliers.fillna(False)

    # 2. Rolling median + rolling MAD (past-only window to avoid future leakage)
    roll_med = active_df.rolling(
        window=rolling_window_steps, min_periods=max(4, rolling_window_steps // 4)
    ).median()
    abs_dev = (active_df - roll_med).abs()
    roll_mad = abs_dev.rolling(
        window=rolling_window_steps, min_periods=max(4, rolling_window_steps // 4)
    ).median()
    # Scale MAD by 1.4826 for normal-consistency; guard against zero MAD
    scaled_mad = (roll_mad * 1.4826).replace(0.0, np.nan)
    rolling_outliers = (abs_dev > (rolling_z_threshold * scaled_mad)).fillna(False)

    combined = iqr_outliers & rolling_outliers
    stats = {
        "iqr_flagged_cells": int(iqr_outliers.to_numpy().sum()),
        "rolling_flagged_cells": int(rolling_outliers.to_numpy().sum()),
        "combined_outlier_cells": int(combined.to_numpy().sum()),
        "consumers_with_outliers": int((combined.sum(axis=0) > 0).sum()),
    }
    return combined, stats


def clean_dataset(
    df: pd.DataFrame,
    timestamp_column: str = "timestamp",
    missing_data_policy: str = "preserve_with_flags",
    handle_infinities: str = "replace_with_nan",
    flag_leading_zeros: bool = True,
    outlier_enabled: bool = True,
    iqr_multiplier: float = 3.0,
    rolling_window_steps: int = 96,
    rolling_z_threshold: float = 5.0,
) -> CleaningResult:
    """Clean the ingested wide DataFrame while preserving original values and missingness."""
    if timestamp_column not in df.columns:
        raise KeyError(f"Timestamp column {timestamp_column!r} not found.")

    initial_rows = len(df)
    initial_cols = df.shape[1]

    work_df = df.copy()

    # 1. Remove duplicate columns if any (keep first occurrence)
    dup_col_mask = work_df.columns.duplicated(keep="first")
    removed_dup_cols = int(dup_col_mask.sum())
    if removed_dup_cols > 0:
        logger.warning("Dropping %d duplicate column(s).", removed_dup_cols)
        work_df = work_df.loc[:, ~dup_col_mask]

    # 2. Standardize timestamps & drop rows with unparseable NaT timestamps
    work_df[timestamp_column] = pd.to_datetime(work_df[timestamp_column], errors="coerce")
    null_ts_rows = int(work_df[timestamp_column].isna().sum())
    if null_ts_rows > 0:
        logger.warning("Dropping %d row(s) with null/unparseable timestamps.", null_ts_rows)
        work_df = work_df.dropna(subset=[timestamp_column])

    # 3. Sort chronologically
    was_sorted = bool(work_df[timestamp_column].is_monotonic_increasing)
    if not was_sorted:
        logger.info("Sorting dataset chronologically by %r.", timestamp_column)
        work_df = work_df.sort_values(timestamp_column, kind="mergesort")

    # 4. Deduplicate timestamps (keep first)
    dup_ts_count = int(work_df[timestamp_column].duplicated(keep="first").sum())
    if dup_ts_count > 0:
        logger.warning("Removing %d duplicate timestamp row(s) (keeping first).", dup_ts_count)
        work_df = work_df.drop_duplicates(subset=[timestamp_column], keep="first")

    work_df = work_df.reset_index(drop=True)
    consumer_cols = [c for c in work_df.columns if c != timestamp_column]

    # 5. Handle infinities
    inf_count = int(np.isinf(work_df[consumer_cols].to_numpy(dtype=np.float64, copy=False)).sum())
    if inf_count > 0 and handle_infinities == "replace_with_nan":
        logger.warning("Replacing %d infinite value(s) with NaN.", inf_count)
        work_df[consumer_cols] = work_df[consumer_cols].replace([np.inf, -np.inf], np.nan)

    # 6. Flag leading zeros per consumer (consumer not yet active)
    lz_mask_df = pd.DataFrame(False, index=work_df.index, columns=consumer_cols)
    lz_total_cells = 0
    consumers_with_lz = 0
    if flag_leading_zeros:
        lz_counts = compute_leading_zero_counts(work_df[consumer_cols])
        consumers_with_lz = int((lz_counts > 0).sum())
        lz_total_cells = int(lz_counts.sum())
        row_positions = np.arange(len(work_df))[:, None]
        lz_arr = row_positions < lz_counts.to_numpy()[None, :]
        lz_mask_df = pd.DataFrame(lz_arr, index=work_df.index, columns=consumer_cols)
        logger.info(
            "Flagged %d leading-zero onboarding cells across %d consumers.",
            lz_total_cells,
            consumers_with_lz,
        )

    # 7. Outlier flagging (flag only, preserve original values)
    outlier_mask_df = pd.DataFrame(False, index=work_df.index, columns=consumer_cols)
    outlier_stats = {
        "iqr_flagged_cells": 0,
        "rolling_flagged_cells": 0,
        "combined_outlier_cells": 0,
        "consumers_with_outliers": 0,
    }
    if outlier_enabled:
        outlier_mask_df, outlier_stats = detect_outliers_iqr_and_rolling(
            work_df[consumer_cols],
            leading_zero_mask=lz_mask_df if flag_leading_zeros else None,
            iqr_multiplier=iqr_multiplier,
            rolling_window_steps=rolling_window_steps,
            rolling_z_threshold=rolling_z_threshold,
        )
        logger.info("Outlier detection complete: %s", outlier_stats)

    missing_after = int(work_df[consumer_cols].isna().sum().sum())
    summary: dict[str, Any] = {
        "initial_rows": initial_rows,
        "initial_columns": initial_cols,
        "final_rows": int(len(work_df)),
        "final_columns": int(work_df.shape[1]),
        "removed_duplicate_columns": removed_dup_cols,
        "dropped_null_timestamp_rows": null_ts_rows,
        "was_chronologically_sorted": was_sorted,
        "removed_duplicate_timestamp_rows": dup_ts_count,
        "infinities_replaced_with_nan": inf_count,
        "missing_data_policy": missing_data_policy,
        "missing_cells_retained": missing_after,
        "leading_zero_flagging_enabled": flag_leading_zeros,
        "leading_zero_cells_flagged": lz_total_cells,
        "consumers_with_leading_zeros": consumers_with_lz,
        "outlier_detection_enabled": outlier_enabled,
        "outlier_iqr_multiplier": iqr_multiplier,
        "outlier_rolling_window_steps": rolling_window_steps,
        "outlier_rolling_z_threshold": rolling_z_threshold,
        **outlier_stats,
    }

    return CleaningResult(
        cleaned_df=work_df,
        leading_zero_mask=lz_mask_df,
        outlier_mask=outlier_mask_df,
        summary=summary,
    )
