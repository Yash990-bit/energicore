"""Hourly aggregation of 15-minute electricity readings into analytical Parquet datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from energicore.utils.logging_config import get_logger

logger = get_logger("data.aggregation")


@dataclass
class AggregationResult:
    """Outputs and summary statistics from hourly aggregation."""

    hourly_tidy_df: pd.DataFrame
    hourly_total_df: pd.DataFrame
    summary_df: pd.DataFrame
    metadata: dict[str, Any]


def to_wide_format(tidy_df: pd.DataFrame) -> pd.DataFrame:
    """Convert tidy hourly consumption DataFrame to wide format (timestamp x consumer_id)."""
    wide = tidy_df.pivot(index="timestamp", columns="consumer_id", values="consumption")
    wide = wide.sort_index()
    wide.columns.name = None
    return wide.reset_index()


def aggregate_to_hourly(
    cleaned_df: pd.DataFrame,
    leading_zero_mask: pd.DataFrame | None = None,
    outlier_mask: pd.DataFrame | None = None,
    timestamp_column: str = "timestamp",
    expected_obs_per_hour: int = 4,
    min_obs_for_complete: int = 4,
    method: str = "mean",
    interval_convention: str = "ending",
) -> AggregationResult:
    """Aggregate 15-minute kW readings to hourly kWh/kW in tidy and aggregate-total formats.

    Parameters
    ----------
    interval_convention:
        'ending' (default for UCI LD2011_2014): timestamps like 00:15, 00:30, 00:45, 01:00
        belong to the hour starting at 00:00 (equivalent to `closed='right', label='left'`).
        'starting': timestamps are floored directly with `floor('1h')`.
    """
    if timestamp_column not in cleaned_df.columns:
        raise KeyError(f"Timestamp column {timestamp_column!r} not found.")
    if method not in {"mean", "sum"}:
        raise ValueError(f"Unsupported aggregation method: {method}")

    consumer_cols = [c for c in cleaned_df.columns if c != timestamp_column]
    ts = pd.to_datetime(cleaned_df[timestamp_column])

    if interval_convention == "ending":
        # Shift by -1 microsecond so 01:00:00 maps to 00:00:00 hour bucket
        hour_bucket = (ts - pd.Timedelta(microseconds=1)).dt.floor("1h")
    elif interval_convention == "starting":
        hour_bucket = ts.dt.floor("1h")
    else:
        raise ValueError(f"Unsupported interval_convention: {interval_convention}")

    values_df = cleaned_df[consumer_cols]
    grouped_vals = values_df.groupby(hour_bucket, sort=True)

    if method == "mean":
        agg_values = grouped_vals.mean()
    else:
        agg_values = grouped_vals.sum(min_count=1)

    obs_counts = grouped_vals.count()

    # Leading-zero mask aggregation: an hour is NOT_YET_ACTIVE if all valid readings in it are leading zeros
    if leading_zero_mask is not None:
        lz_hour_all = leading_zero_mask.groupby(hour_bucket, sort=True).all()
    else:
        lz_hour_all = pd.DataFrame(False, index=agg_values.index, columns=consumer_cols)

    # Outlier mask aggregation: an hour is OUTLIER_FLAGGED if any reading in it was flagged
    if outlier_mask is not None:
        outlier_hour_any = outlier_mask.groupby(hour_bucket, sort=True).any()
    else:
        outlier_hour_any = pd.DataFrame(False, index=agg_values.index, columns=consumer_cols)

    hour_index = agg_values.index
    n_hours = len(hour_index)
    n_consumers = len(consumer_cols)

    # Vectorized construction of tidy DataFrame (avoids slow multi-index melt overhead)
    ts_arr = np.repeat(hour_index.to_numpy(), n_consumers)
    cid_arr = np.tile(np.array(consumer_cols, dtype=object), n_hours)
    val_arr = agg_values.to_numpy(dtype=np.float64).ravel()
    cnt_arr = obs_counts.to_numpy(dtype=np.int8).ravel()
    complete_arr = cnt_arr >= min_obs_for_complete
    lz_arr = lz_hour_all.to_numpy(dtype=bool).ravel()
    out_arr = outlier_hour_any.to_numpy(dtype=bool).ravel()

    # Assign quality flags in priority order
    flag_arr = np.full(val_arr.shape, "VALID", dtype=object)
    flag_arr[out_arr] = "OUTLIER_FLAGGED"
    flag_arr[~complete_arr & (cnt_arr > 0)] = "INCOMPLETE_WINDOW"
    flag_arr[lz_arr] = "NOT_YET_ACTIVE"
    flag_arr[cnt_arr == 0] = "MISSING"

    tidy_df = pd.DataFrame(
        {
            "timestamp": ts_arr,
            "consumer_id": pd.Series(cid_arr, dtype="string"),
            "consumption": val_arr,
            "observation_count": cnt_arr,
            "is_complete": complete_arr,
            "quality_flag": pd.Series(flag_arr, dtype="string"),
        }
    )

    # Aggregate total hourly series across all consumers (for Phase 2 system-level forecasting)
    val_mat = agg_values.to_numpy(dtype=np.float64)
    lz_mat = lz_hour_all.to_numpy(dtype=bool)
    cnt_mat = obs_counts.to_numpy(dtype=np.int8)
    out_mat = outlier_hour_any.to_numpy(dtype=bool)

    total_consumption = np.nansum(val_mat, axis=1)
    active_consumers = (~lz_mat & (cnt_mat > 0)).sum(axis=1).astype(np.int32)
    complete_consumers = (cnt_mat >= min_obs_for_complete).sum(axis=1).astype(np.int32)
    outlier_consumers = out_mat.sum(axis=1).astype(np.int32)

    hourly_total_df = pd.DataFrame(
        {
            "timestamp": hour_index.to_numpy(),
            "total_consumption": total_consumption,
            "active_consumer_count": active_consumers,
            "complete_consumer_count": complete_consumers,
            "outlier_consumer_count": outlier_consumers,
        }
    )

    # Consumer-level hourly aggregation summary
    summary_df = pd.DataFrame(
        {
            "consumer_id": consumer_cols,
            "total_hours": n_hours,
            "complete_hours": (cnt_mat >= min_obs_for_complete).sum(axis=0).astype("int64"),
            "incomplete_hours": ((cnt_mat > 0) & (cnt_mat < min_obs_for_complete)).sum(axis=0).astype("int64"),
            "missing_hours": (cnt_mat == 0).sum(axis=0).astype("int64"),
            "not_yet_active_hours": lz_mat.sum(axis=0).astype("int64"),
            "outlier_flagged_hours": out_mat.sum(axis=0).astype("int64"),
            "mean_hourly_kwh": np.round(np.nanmean(val_mat, axis=0), 4),
            "max_hourly_kwh": np.round(np.nanmax(val_mat, axis=0), 4),
        }
    )

    flag_counts = tidy_df["quality_flag"].value_counts().to_dict()
    metadata = {
        "total_hours": int(n_hours),
        "total_consumers": int(n_consumers),
        "total_tidy_rows": int(len(tidy_df)),
        "complete_windows": int(complete_arr.sum()),
        "incomplete_windows": int((~complete_arr & (cnt_arr > 0)).sum()),
        "missing_windows": int((cnt_arr == 0).sum()),
        "quality_flag_counts": {str(k): int(v) for k, v in flag_counts.items()},
        "method": method,
        "interval_convention": interval_convention,
        "expected_obs_per_hour": expected_obs_per_hour,
        "datetime_min": hour_index.min().isoformat() if n_hours > 0 else None,
        "datetime_max": hour_index.max().isoformat() if n_hours > 0 else None,
    }

    logger.info(
        "Hourly aggregation complete: %d hours x %d consumers (%d tidy rows), flags=%s",
        n_hours,
        n_consumers,
        len(tidy_df),
        metadata["quality_flag_counts"],
    )
    return AggregationResult(
        hourly_tidy_df=tidy_df,
        hourly_total_df=hourly_total_df,
        summary_df=summary_df,
        metadata=metadata,
    )


def save_hourly_outputs(
    result: AggregationResult,
    processed_dir: Path,
    summary_dir: Path,
) -> dict[str, Path]:
    """Persist tidy hourly Parquet, aggregate total Parquet, and summary CSV."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    tidy_path = processed_dir / "hourly_consumption.parquet"
    total_path = processed_dir / "hourly_aggregate_total.parquet"
    summary_path = summary_dir / "hourly_aggregation_summary.csv"

    result.hourly_tidy_df.to_parquet(tidy_path, index=False, compression="snappy")
    result.hourly_total_df.to_parquet(total_path, index=False, compression="snappy")
    result.summary_df.to_csv(summary_path, index=False)

    logger.info(
        "Saved hourly Parquet outputs: %s (%.2f MB), %s (%.2f MB)",
        tidy_path,
        tidy_path.stat().st_size / (1024 * 1024),
        total_path,
        total_path.stat().st_size / (1024 * 1024),
    )
    return {
        "hourly_consumption_parquet": tidy_path,
        "hourly_aggregate_total_parquet": total_path,
        "hourly_aggregation_summary_csv": summary_path,
    }
