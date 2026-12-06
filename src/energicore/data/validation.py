"""Structural, temporal, value, and consumer-level data quality validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from energicore.quality.checks import (
    CheckStatus,
    QualityCheckResult,
    overall_validation_status,
    summarize_check_statuses,
)
from energicore.utils.logging_config import get_logger

logger = get_logger("data.validation")


@dataclass
class ValidationReport:
    """Complete validation output across structural, temporal, value, and consumer dimensions."""

    overall_status: CheckStatus
    status_counts: dict[str, int]
    checks: list[QualityCheckResult]
    dataset_metrics: dict[str, Any]
    consumer_stats: pd.DataFrame

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_status": self.overall_status.value,
            "status_counts": self.status_counts,
            "dataset_metrics": self.dataset_metrics,
            "checks": [c.to_dict() for c in self.checks],
        }


def compute_leading_zero_counts(values_df: pd.DataFrame) -> pd.Series:
    """Return the number of leading zero observations per consumer before first positive reading."""
    arr = values_df.to_numpy(dtype=np.float64, copy=False)
    pos_mask = arr > 0
    has_pos = pos_mask.any(axis=0)
    first_pos_idx = np.argmax(pos_mask, axis=0)
    counts = np.where(has_pos, first_pos_idx, arr.shape[0])
    return pd.Series(counts, index=values_df.columns, dtype="int64")


def validate_dataset(
    df: pd.DataFrame,
    timestamp_column: str = "timestamp",
    expected_consumers: int = 370,
    expected_frequency: str = "15min",
) -> ValidationReport:
    """Run all structural, temporal, value, and consumer-level quality checks."""
    checks: list[QualityCheckResult] = []
    consumer_cols = [c for c in df.columns if c != timestamp_column]

    # --- A. Structural Validation ---
    has_ts_col = timestamp_column in df.columns
    is_dt_dtype = has_ts_col and pd.api.types.is_datetime64_any_dtype(df[timestamp_column])
    null_ts_count = int(df[timestamp_column].isna().sum()) if has_ts_col else len(df)
    checks.append(
        QualityCheckResult(
            name="timestamp_column_and_dtype",
            category="structural",
            status=(
                CheckStatus.PASS
                if (has_ts_col and is_dt_dtype and null_ts_count == 0)
                else CheckStatus.FAIL
            ),
            message=(
                f"Timestamp column '{timestamp_column}' present={has_ts_col}, "
                f"datetime_dtype={is_dt_dtype}, unparseable_nulls={null_ts_count}."
            ),
            metrics={
                "has_timestamp_column": has_ts_col,
                "is_datetime_dtype": bool(is_dt_dtype),
                "null_timestamp_count": null_ts_count,
            },
        )
    )

    actual_consumers = len(consumer_cols)
    dup_col_count = int(df.columns.duplicated().sum())
    checks.append(
        QualityCheckResult(
            name="consumer_count_and_uniqueness",
            category="structural",
            status=(
                CheckStatus.PASS
                if (actual_consumers == expected_consumers and dup_col_count == 0)
                else CheckStatus.FAIL
            ),
            message=(
                f"Found {actual_consumers} consumer columns (expected {expected_consumers}), "
                f"duplicate columns={dup_col_count}."
            ),
            metrics={
                "actual_consumers": actual_consumers,
                "expected_consumers": expected_consumers,
                "duplicate_columns": dup_col_count,
            },
        )
    )

    ts = df[timestamp_column] if has_ts_col else pd.Series(dtype="datetime64[ns]")
    valid_ts = ts.dropna()
    dup_ts_count = int(valid_ts.duplicated().sum())
    is_monotonic = bool(valid_ts.is_monotonic_increasing)
    checks.append(
        QualityCheckResult(
            name="timestamp_uniqueness_and_ordering",
            category="structural",
            status=(
                CheckStatus.PASS
                if (dup_ts_count == 0 and is_monotonic)
                else (CheckStatus.FAIL if dup_ts_count > 0 else CheckStatus.WARNING)
            ),
            message=(
                f"Duplicate timestamps={dup_ts_count}, monotonic_increasing={is_monotonic}."
            ),
            metrics={
                "duplicate_timestamp_count": dup_ts_count,
                "is_monotonic_increasing": is_monotonic,
            },
        )
    )

    # --- B. Temporal Validation ---
    expected_delta = pd.Timedelta(expected_frequency)
    sorted_unique_ts = valid_ts.drop_duplicates().sort_values()
    diffs = sorted_unique_ts.diff().dropna()
    unexpected_interval_count = int((diffs != expected_delta).sum()) if not diffs.empty else 0

    missing_timestamp_count = 0
    expected_grid_count = 0
    if len(sorted_unique_ts) >= 2:
        full_grid = pd.date_range(
            start=sorted_unique_ts.iloc[0],
            end=sorted_unique_ts.iloc[-1],
            freq=expected_frequency,
        )
        expected_grid_count = int(len(full_grid))
        missing_timestamp_count = int(len(full_grid.difference(sorted_unique_ts)))

    temporal_status = CheckStatus.PASS
    if missing_timestamp_count > 0 or unexpected_interval_count > 0:
        temporal_status = CheckStatus.WARNING

    checks.append(
        QualityCheckResult(
            name="temporal_continuity_and_spacing",
            category="temporal",
            status=temporal_status,
            message=(
                f"Expected grid={expected_grid_count}, observed unique={len(sorted_unique_ts)}, "
                f"missing timestamps={missing_timestamp_count}, unexpected intervals={unexpected_interval_count}."
            ),
            metrics={
                "expected_frequency": expected_frequency,
                "expected_grid_count": expected_grid_count,
                "observed_unique_timestamps": int(len(sorted_unique_ts)),
                "missing_timestamp_count": missing_timestamp_count,
                "unexpected_interval_count": unexpected_interval_count,
            },
        )
    )

    # --- C. Value Validation ---
    values_df = df[consumer_cols]
    non_numeric_cols = [c for c in consumer_cols if not pd.api.types.is_numeric_dtype(values_df[c])]
    checks.append(
        QualityCheckResult(
            name="numeric_dtypes",
            category="value",
            status=CheckStatus.PASS if not non_numeric_cols else CheckStatus.FAIL,
            message=f"Non-numeric consumer columns: {len(non_numeric_cols)}.",
            metrics={"non_numeric_column_count": len(non_numeric_cols)},
        )
    )

    arr = values_df.to_numpy(dtype=np.float64, copy=False)
    total_cells = int(arr.size)
    missing_count = int(np.isnan(arr).sum())
    inf_count = int(np.isinf(arr).sum())
    neg_count = int((arr < 0).sum())
    zero_count = int((arr == 0).sum())

    checks.append(
        QualityCheckResult(
            name="missing_and_infinite_values",
            category="value",
            status=(
                CheckStatus.FAIL
                if inf_count > 0
                else (CheckStatus.WARNING if missing_count > 0 else CheckStatus.PASS)
            ),
            message=(
                f"Missing (NaN) cells={missing_count:,} ({missing_count / max(total_cells, 1) * 100:.4f}%), "
                f"infinite cells={inf_count:,}."
            ),
            metrics={
                "total_cells": total_cells,
                "missing_count": missing_count,
                "missing_pct": round(missing_count / max(total_cells, 1) * 100.0, 6),
                "infinite_count": inf_count,
            },
        )
    )

    checks.append(
        QualityCheckResult(
            name="negative_readings",
            category="value",
            status=CheckStatus.FAIL if neg_count > 0 else CheckStatus.PASS,
            message=f"Negative electricity readings={neg_count:,}.",
            metrics={"negative_count": neg_count},
        )
    )

    # Leading zeros vs active zeros & constant series
    lz_counts = compute_leading_zero_counts(values_df)
    total_leading_zeros = int(lz_counts.sum())
    active_zero_count = zero_count - total_leading_zeros
    constant_series_count = int((values_df.nunique(dropna=True) <= 1).sum())

    checks.append(
        QualityCheckResult(
            name="zeros_and_leading_onboarding",
            category="value",
            status=(
                CheckStatus.WARNING
                if (total_leading_zeros > 0 or constant_series_count > 0)
                else CheckStatus.PASS
            ),
            message=(
                f"Total zeros={zero_count:,} (leading onboarding zeros={total_leading_zeros:,} across "
                f"{int((lz_counts > 0).sum())} consumers; active-period zeros={active_zero_count:,}); "
                f"constant-value series={constant_series_count}."
            ),
            metrics={
                "total_zero_count": zero_count,
                "leading_zero_count": total_leading_zeros,
                "consumers_with_leading_zeros": int((lz_counts > 0).sum()),
                "active_zero_count": active_zero_count,
                "constant_series_count": constant_series_count,
            },
        )
    )

    # --- D. Consumer-Level Quality ---
    n_rows = len(df)
    col_missing = np.isnan(arr).sum(axis=0)
    col_zeros = (arr == 0).sum(axis=0)
    col_negs = (arr < 0).sum(axis=0)
    col_min = np.nanmin(arr, axis=0)
    col_max = np.nanmax(arr, axis=0)
    col_mean = np.nanmean(arr, axis=0)
    col_median = np.nanmedian(arr, axis=0)
    col_std = np.nanstd(arr, axis=0)

    consumer_stats = pd.DataFrame(
        {
            "consumer_id": consumer_cols,
            "total_observations": n_rows,
            "missing_count": col_missing.astype("int64"),
            "missing_pct": np.round(col_missing / max(n_rows, 1) * 100.0, 4),
            "zero_count": col_zeros.astype("int64"),
            "leading_zero_count": lz_counts.values,
            "active_zero_count": (col_zeros - lz_counts.values).astype("int64"),
            "negative_count": col_negs.astype("int64"),
            "min_kw": np.round(col_min, 4),
            "max_kw": np.round(col_max, 4),
            "mean_kw": np.round(col_mean, 4),
            "median_kw": np.round(col_median, 4),
            "std_kw": np.round(col_std, 4),
            "duplicate_timestamp_observations": dup_ts_count,
        }
    )

    # --- E. Dataset-Level Summary ---
    valid_obs = total_cells - missing_count - inf_count
    date_coverage_pct = (
        round(len(sorted_unique_ts) / expected_grid_count * 100.0, 4)
        if expected_grid_count > 0
        else 0.0
    )
    dataset_metrics = {
        "total_records": int(n_rows),
        "total_consumers": int(actual_consumers),
        "total_cells": total_cells,
        "overall_missing_pct": round(missing_count / max(total_cells, 1) * 100.0, 6),
        "duplicate_timestamp_count": dup_ts_count,
        "unexpected_interval_count": unexpected_interval_count,
        "missing_timestamp_count": missing_timestamp_count,
        "date_coverage_pct": date_coverage_pct,
        "valid_observation_pct": round(valid_obs / max(total_cells, 1) * 100.0, 6),
        "datetime_min": valid_ts.min().isoformat() if not valid_ts.empty else None,
        "datetime_max": valid_ts.max().isoformat() if not valid_ts.empty else None,
    }

    overall = overall_validation_status(checks)
    status_counts = summarize_check_statuses(checks)
    logger.info(
        "Validation complete: overall=%s, counts=%s",
        overall.value,
        status_counts,
    )

    return ValidationReport(
        overall_status=overall,
        status_counts=status_counts,
        checks=checks,
        dataset_metrics=dataset_metrics,
        consumer_stats=consumer_stats,
    )
