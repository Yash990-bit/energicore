"""Rolling-origin backtesting framework with strict split isolation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import pandas as pd

from energicore.evaluation.metrics import compute_all_metrics
from energicore.forecasting.base import BaseForecaster
from energicore.utils.logging_config import get_logger

logger = get_logger("evaluation.backtesting")


@dataclass
class BacktestResult:
    """Complete rolling-origin evaluation output for a single model and split."""

    model_name: str
    model_version: str
    split_name: str
    horizon: int
    stride_hours: int
    valid_origins: int
    excluded_origins: int
    exclusion_reasons: dict[str, int]
    inference_duration_seconds: float
    overall_metrics: dict[str, Any]
    horizon_metrics: pd.DataFrame
    forecasts_df: pd.DataFrame


def run_rolling_backtest(
    model: BaseForecaster,
    full_df: pd.DataFrame,
    split_name: str,
    split_start: str | pd.Timestamp,
    split_end: str | pd.Timestamp,
    horizon: int = 24,
    stride_hours: int = 24,
    min_history_hours: int = 168,
    timestamp_column: str = "timestamp",
    target_column: str = "total_consumption",
    target_unit: str = "kWh",
) -> BacktestResult:
    """Evaluate a forecaster over rolling origins whose full 24h target falls inside [split_start, split_end].

    Historical observations strictly <= origin_timestamp may come from earlier splits
    (legitimate past context), while every target timestamp belongs strictly to [split_start, split_end].
    """
    work = full_df[[timestamp_column, target_column]].copy()
    work[timestamp_column] = pd.to_datetime(work[timestamp_column])
    work = work.sort_values(timestamp_column).reset_index(drop=True)
    actual_lookup = work.set_index(timestamp_column)[target_column]

    s_start = pd.Timestamp(split_start)
    s_end = pd.Timestamp(split_end)

    # First candidate origin is 1h before s_start (so t+1h == s_start)
    first_candidate = max(
        s_start - pd.Timedelta(hours=1),
        work[timestamp_column].min() + pd.Timedelta(hours=min_history_hours),
    )
    last_candidate = s_end - pd.Timedelta(hours=horizon)

    if first_candidate > last_candidate:
        raise ValueError(
            f"Split [{s_start}, {s_end}] is too short for horizon={horizon} and min_history={min_history_hours}."
        )

    candidate_origins = pd.date_range(
        start=first_candidate,
        end=last_candidate,
        freq=f"{stride_hours}h",
    )

    exclusion_reasons: dict[str, int] = {}
    forecast_frames: list[pd.DataFrame] = []

    t0 = time.perf_counter()
    for origin in candidate_origins:
        if origin not in actual_lookup.index:
            exclusion_reasons["missing_origin_timestamp"] = (
                exclusion_reasons.get("missing_origin_timestamp", 0) + 1
            )
            continue

        hist_count = int((work[timestamp_column] <= origin).sum())
        if hist_count < min_history_hours:
            exclusion_reasons["insufficient_history"] = (
                exclusion_reasons.get("insufficient_history", 0) + 1
            )
            continue

        target_ts = [origin + pd.Timedelta(hours=h) for h in range(1, horizon + 1)]
        if not all(ts in actual_lookup.index for ts in target_ts):
            exclusion_reasons["incomplete_target_horizon"] = (
                exclusion_reasons.get("incomplete_target_horizon", 0) + 1
            )
            continue

        if target_ts[0] < s_start or target_ts[-1] > s_end:
            exclusion_reasons["outside_split_bounds"] = (
                exclusion_reasons.get("outside_split_bounds", 0) + 1
            )
            continue

        # Slice history strictly <= origin to make leakage structurally impossible
        hist_slice = work[work[timestamp_column] <= origin]
        fc_df = model.predict_horizon(
            history_df=hist_slice,
            origin_timestamp=origin,
            horizon=horizon,
            timestamp_column=timestamp_column,
            target_column=target_column,
        )
        fc_df["actual_demand"] = [float(actual_lookup.loc[ts]) for ts in fc_df["target_timestamp"]]
        fc_df["residual"] = fc_df["actual_demand"] - fc_df["predicted_demand"]
        fc_df["split"] = split_name
        forecast_frames.append(fc_df)
        if len(forecast_frames) % 50 == 0:
            logger.info(
                "Backtest [%s | %s] progress: %d/%d origins...",
                model.model_name,
                split_name,
                len(forecast_frames),
                len(candidate_origins),
            )

    inference_duration = time.perf_counter() - t0
    if not forecast_frames:
        raise RuntimeError(
            f"No valid forecast origins evaluated for {model.model_name} on {split_name}. "
            f"Exclusions: {exclusion_reasons}"
        )

    all_fc = pd.concat(forecast_frames, ignore_index=True)
    overall_metrics = compute_all_metrics(
        all_fc["actual_demand"], all_fc["predicted_demand"], unit=target_unit
    )

    horizon_rows = []
    for h, grp in all_fc.groupby("horizon"):
        m = compute_all_metrics(grp["actual_demand"], grp["predicted_demand"], unit=target_unit)
        horizon_rows.append({"horizon": int(h), **m})
    horizon_df = pd.DataFrame(horizon_rows).sort_values("horizon").reset_index(drop=True)

    excluded_total = sum(exclusion_reasons.values())
    logger.info(
        "Backtest [%s | %s]: origins=%d (excluded=%d), MAE=%.2f, RMSE=%.2f, WAPE=%.2f%% (%.2fs)",
        model.model_name,
        split_name,
        len(forecast_frames),
        excluded_total,
        overall_metrics["mae"],
        overall_metrics["rmse"],
        overall_metrics["wape_pct"] if overall_metrics["wape_pct"] is not None else -1.0,
        inference_duration,
    )

    return BacktestResult(
        model_name=model.model_name,
        model_version=model.model_version,
        split_name=split_name,
        horizon=horizon,
        stride_hours=stride_hours,
        valid_origins=len(forecast_frames),
        excluded_origins=excluded_total,
        exclusion_reasons=exclusion_reasons,
        inference_duration_seconds=round(inference_duration, 4),
        overall_metrics=overall_metrics,
        horizon_metrics=horizon_df,
        forecasts_df=all_fc,
    )
