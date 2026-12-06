"""Model comparison tables and selection logic based strictly on validation results."""

from __future__ import annotations

from typing import Any

import pandas as pd

from energicore.evaluation.backtesting import BacktestResult


def build_comparison_table(
    results: list[BacktestResult],
    training_durations: dict[str, float] | None = None,
    feature_configs: dict[str, str] | None = None,
    model_params: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Build a unified comparison DataFrame across models and splits."""
    train_durs = training_durations or {}
    feat_cfgs = feature_configs or {}
    params_map = model_params or {}

    rows: list[dict[str, Any]] = []
    for res in results:
        m = res.overall_metrics
        rows.append(
            {
                "model_name": res.model_name,
                "model_version": res.model_version,
                "split": res.split_name,
                "horizon": res.horizon,
                "valid_origins": res.valid_origins,
                "excluded_origins": res.excluded_origins,
                "n_samples": m["n_samples"],
                "unit": m["unit"],
                "mae": m["mae"],
                "rmse": m["rmse"],
                "wape_pct": m["wape_pct"],
                "smape_pct": m["smape_pct"],
                "bias": m["bias"],
                "training_duration_s": train_durs.get(res.model_name, 0.0),
                "inference_duration_s": res.inference_duration_seconds,
                "feature_config": feat_cfgs.get(res.model_name, "history_only"),
                "model_params": params_map.get(res.model_name, "{}"),
            }
        )
    return pd.DataFrame(rows)


def select_best_validation_model(comparison_df: pd.DataFrame) -> str:
    """Select the winning model strictly from validation split MAE (tie-break: RMSE)."""
    val_df = comparison_df[comparison_df["split"] == "validation"].copy()
    if val_df.empty:
        raise ValueError("No validation results available for model selection.")
    val_df = val_df.sort_values(["mae", "rmse"], ascending=[True, True])
    return str(val_df.iloc[0]["model_name"])
