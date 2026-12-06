"""Controlled robustness stress-testing scenarios for EnergiCore models."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from energicore.evaluation.metrics import compute_all_metrics
from energicore.forecasting.base import BaseForecaster


def apply_stress_perturbation(
    history_df: pd.DataFrame,
    origin_ts: pd.Timestamp,
    scenario_name: str,
    timestamp_col: str = "timestamp",
    target_col: str = "total_consumption",
    seed: int = 42,
) -> pd.DataFrame:
    """Apply a controlled, explicitly simulated perturbation strictly up to `origin_ts`."""
    rng = np.random.default_rng(seed)
    df = history_df.copy()
    ts = pd.to_datetime(df[timestamp_col])
    hist_mask = ts <= origin_ts
    recent_idx = df.index[hist_mask][-168:]

    if scenario_name == "missing_1pct":
        drop_idx = rng.choice(recent_idx, size=max(1, int(0.01 * len(recent_idx))), replace=False)
        df.loc[drop_idx, target_col] = np.nan
    elif scenario_name == "missing_5pct":
        drop_idx = rng.choice(recent_idx, size=max(1, int(0.05 * len(recent_idx))), replace=False)
        df.loc[drop_idx, target_col] = np.nan
    elif scenario_name == "missing_10pct":
        drop_idx = rng.choice(recent_idx, size=max(1, int(0.10 * len(recent_idx))), replace=False)
        df.loc[drop_idx, target_col] = np.nan
    elif scenario_name == "missing_block_6h":
        df.loc[recent_idx[-6:], target_col] = np.nan
    elif scenario_name == "missing_block_24h":
        df.loc[recent_idx[-24:], target_col] = np.nan
    elif scenario_name == "delayed_input_6h":
        df.loc[recent_idx[-6:], target_col] = np.nan
    elif scenario_name == "demand_shift_plus_20pct":
        df.loc[recent_idx, target_col] = df.loc[recent_idx, target_col] * 1.20
    elif scenario_name == "synthetic_peak_spike":
        df.loc[recent_idx[-1], target_col] = df.loc[recent_idx[-1], target_col] * 1.50
    elif scenario_name == "gaussian_noise_5pct":
        vals = df.loc[recent_idx, target_col].to_numpy(dtype=np.float64)
        noise = rng.normal(0.0, 0.05 * np.nanstd(vals), size=len(vals))
        df.loc[recent_idx, target_col] = np.maximum(0.0, vals + noise)
    else:
        raise ValueError(f"Unknown stress scenario: {scenario_name!r}")
    return df


def evaluate_stress_scenarios(
    model: BaseForecaster,
    full_df: pd.DataFrame,
    origins: list[pd.Timestamp],
    scenarios: list[str],
    horizon: int = 24,
    timestamp_col: str = "timestamp",
    target_col: str = "total_consumption",
    target_unit: str = "MW",
) -> dict[str, Any]:
    """Run baseline vs simulated stress scenarios and distinguish safe failures from silent errors."""
    work = full_df[[timestamp_col, target_col]].copy()
    work[timestamp_col] = pd.to_datetime(work[timestamp_col])
    lookup = work.set_index(timestamp_col)[target_col]

    def _run_origins(perturbation: str | None) -> tuple[dict[str, Any], int, int]:
        rows: list[pd.DataFrame] = []
        failed_origins = 0
        for i, origin in enumerate(origins):
            hist = work[work[timestamp_col] <= origin].copy()
            if perturbation is not None:
                hist = apply_stress_perturbation(
                    hist,
                    origin_ts=origin,
                    scenario_name=perturbation,
                    timestamp_col=timestamp_col,
                    target_col=target_col,
                    seed=42 + i,
                )
            try:
                fc = model.predict_horizon(
                    history_df=hist,
                    origin_timestamp=origin,
                    horizon=horizon,
                    timestamp_column=timestamp_col,
                    target_column=target_col,
                )
                fc["actual_demand"] = [float(lookup.loc[pd.Timestamp(t)]) for t in fc["target_timestamp"]]
                rows.append(fc)
            except Exception:
                failed_origins += 1

        if not rows:
            return {"status": "SAFE_FAILURE_ALL_ORIGINS", "n_samples": 0}, failed_origins, len(origins)
        merged = pd.concat(rows, ignore_index=True).dropna(subset=["actual_demand", "predicted_demand"])
        if merged.empty:
            return {"status": "SAFE_FAILURE_NO_VALID_SAMPLES", "n_samples": 0}, failed_origins, len(origins)
        metrics = compute_all_metrics(merged["actual_demand"], merged["predicted_demand"], unit=target_unit)
        metrics["status"] = "PARTIAL_SAFE_FAILURE" if failed_origins > 0 else "COMPLETED"
        return metrics, failed_origins, len(origins)

    baseline_metrics, base_fail, n_orig = _run_origins(None)
    results: dict[str, Any] = {}
    for sc in scenarios:
        sc_metrics, sc_fail, _ = _run_origins(sc)
        if "mae" in sc_metrics and "mae" in baseline_metrics:
            abs_deg = round(float(sc_metrics["mae"] - baseline_metrics["mae"]), 4)
            rel_deg = round(float((sc_metrics["mae"] - baseline_metrics["mae"]) / max(baseline_metrics["mae"], 1e-9) * 100.0), 4)
        else:
            abs_deg = None
            rel_deg = None
        results[sc] = {
            "scenario_type": "SIMULATED_STRESS_TEST",
            "scenario": sc,
            "origins_tested": n_orig,
            "failed_origins_safely_caught": sc_fail,
            "baseline_mae": baseline_metrics.get("mae"),
            "perturbed_mae": sc_metrics.get("mae"),
            "absolute_mae_degradation": abs_deg,
            "relative_mae_degradation_pct": rel_deg,
            "perturbed_wape_pct": sc_metrics.get("wape_pct"),
            "status": sc_metrics["status"],
        }

    return {
        "model_name": model.model_name,
        "baseline": baseline_metrics,
        "baseline_failed_origins": base_fail,
        "scenarios": results,
    }
