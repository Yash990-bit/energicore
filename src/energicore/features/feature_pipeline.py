"""End-to-end reusable feature engineering pipeline for multi-horizon forecasting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from energicore.features.calendar_features import build_calendar_features
from energicore.features.feature_validation import validate_feature_matrix
from energicore.features.lag_features import DEFAULT_LAGS, build_lag_features
from energicore.features.rolling_features import DEFAULT_STATS, DEFAULT_WINDOWS, build_rolling_features


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration for origin and target feature generation."""

    lags: tuple[int, ...] = DEFAULT_LAGS
    rolling_windows: tuple[int, ...] = DEFAULT_WINDOWS
    rolling_stats: tuple[str, ...] = DEFAULT_STATS
    include_cyclical: bool = True
    include_annual_cyclical: bool = True


def build_origin_features(
    df: pd.DataFrame,
    timestamp_column: str = "timestamp",
    target_column: str = "total_consumption",
    config: FeatureConfig | None = None,
) -> pd.DataFrame:
    """Build causal origin-level lag and rolling features indexed by origin timestamp."""
    cfg = config or FeatureConfig()
    if timestamp_column not in df.columns or target_column not in df.columns:
        raise KeyError(f"Required columns ({timestamp_column}, {target_column}) missing.")

    work = df[[timestamp_column, target_column]].copy()
    work[timestamp_column] = pd.to_datetime(work[timestamp_column])
    work = work.sort_values(timestamp_column).reset_index(drop=True)

    if work[timestamp_column].duplicated().any():
        raise ValueError("Input series contains duplicate timestamps.")

    series = work.set_index(timestamp_column)[target_column]
    lag_df = build_lag_features(series, lags=cfg.lags, include_origin_value=True)
    roll_df = build_rolling_features(series, windows=cfg.rolling_windows, stats=cfg.rolling_stats)

    origin_features = pd.concat([lag_df, roll_df], axis=1)
    origin_features.index.name = "origin_timestamp"
    return origin_features


def build_horizon_dataset(
    df: pd.DataFrame,
    horizon: int,
    timestamp_column: str = "timestamp",
    target_column: str = "total_consumption",
    config: FeatureConfig | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Construct supervised (X, y, meta) for a specific forecast horizon h >= 1.

    `meta` contains `origin_timestamp` and `target_timestamp` (`origin + h hours`)
    so split filtering can strictly enforce `target_timestamp <= split_end`.
    """
    if horizon < 1:
        raise ValueError(f"Horizon must be >= 1, got {horizon}.")
    cfg = config or FeatureConfig()

    origin_feats = build_origin_features(
        df, timestamp_column=timestamp_column, target_column=target_column, config=cfg
    )
    series = (
        df.assign(**{timestamp_column: pd.to_datetime(df[timestamp_column])})
        .sort_values(timestamp_column)
        .set_index(timestamp_column)[target_column]
    )

    target_ts = origin_feats.index + pd.Timedelta(hours=horizon)
    cal_df = build_calendar_features(
        target_ts,
        prefix="target_",
        include_cyclical=cfg.include_cyclical,
        include_annual_cyclical=cfg.include_annual_cyclical,
    )
    cal_df.index = origin_feats.index

    # Align target strictly by target_timestamp lookup (safe even if gaps exist)
    y_aligned = series.reindex(target_ts)
    y_aligned.index = origin_feats.index

    X_full = pd.concat([origin_feats, cal_df], axis=1)
    valid_mask = (~X_full.isna().any(axis=1)) & (~y_aligned.isna())

    X_clean = X_full.loc[valid_mask].reset_index(drop=True)
    y_clean = y_aligned.loc[valid_mask].astype("float64").reset_index(drop=True)
    meta = pd.DataFrame(
        {
            "origin_timestamp": origin_feats.index[valid_mask],
            "target_timestamp": target_ts[valid_mask],
            "horizon": horizon,
        }
    )

    val_res = validate_feature_matrix(X_clean, allow_nulls=False)
    if not val_res.valid:
        raise ValueError(f"Feature validation failed for horizon={horizon}: {val_res.messages}")

    return X_clean, y_clean, meta


def build_inference_features_for_origin(
    history_df: pd.DataFrame,
    origin_timestamp: pd.Timestamp,
    horizon: int,
    timestamp_column: str = "timestamp",
    target_column: str = "total_consumption",
    config: FeatureConfig | None = None,
) -> pd.DataFrame:
    """Build a single-row feature DataFrame for forecasting `origin_timestamp + horizon` hours."""
    cfg = config or FeatureConfig()
    hist = history_df[pd.to_datetime(history_df[timestamp_column]) <= origin_timestamp].copy()
    origin_feats = build_origin_features(
        hist, timestamp_column=timestamp_column, target_column=target_column, config=cfg
    )
    if origin_timestamp not in origin_feats.index:
        raise KeyError(f"Origin timestamp {origin_timestamp} not found in history.")

    row_origin = origin_feats.loc[[origin_timestamp]]
    if row_origin.isna().any().any():
        missing_cols = row_origin.columns[row_origin.isna().any()].tolist()
        raise ValueError(
            f"Insufficient history at {origin_timestamp} for features: {missing_cols}"
        )

    target_ts = pd.DatetimeIndex([origin_timestamp + pd.Timedelta(hours=horizon)])
    cal_df = build_calendar_features(
        target_ts,
        prefix="target_",
        include_cyclical=cfg.include_cyclical,
        include_annual_cyclical=cfg.include_annual_cyclical,
    )
    cal_df.index = row_origin.index
    return pd.concat([row_origin, cal_df], axis=1)


def save_feature_summary(
    X: pd.DataFrame,
    output_path: Path,
    config: FeatureConfig,
) -> dict[str, Any]:
    """Save feature schema and summary statistics to JSON."""
    val_res = validate_feature_matrix(X, allow_nulls=False)
    summary = {
        "feature_count": int(X.shape[1]),
        "sample_rows_h1": int(X.shape[0]),
        "feature_names": list(X.columns),
        "dtypes": {col: str(dtype) for col, dtype in X.dtypes.items()},
        "lags": list(config.lags),
        "rolling_windows": list(config.rolling_windows),
        "rolling_stats": list(config.rolling_stats),
        "validation": val_res.to_dict(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
