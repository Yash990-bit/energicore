"""Horizon-specific split-conformal calibration and artifact persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from energicore.uncertainty.conformal import compute_finite_sample_conformal_quantile
from energicore.uncertainty.schemas import CalibrationArtifact


def fit_horizon_conformal_calibration(
    calibration_df: pd.DataFrame,
    model_name: str,
    coverage_levels: tuple[float, ...] | list[float] = (0.80, 0.90, 0.95),
    horizon: int = 24,
    min_samples_per_horizon: int = 30,
    calibration_split: str = "validation",
    test_start_timestamp: str | pd.Timestamp | None = None,
) -> CalibrationArtifact:
    """Fit horizon-specific conformal quantiles q_h from chronological calibration forecasts.

    If `test_start_timestamp` is provided, enforces that all calibration target
    timestamps strictly precede `test_start_timestamp` to prevent temporal leakage.
    """
    sub = calibration_df[calibration_df["model_name"] == model_name].copy()
    if sub.empty:
        raise ValueError(f"No calibration rows found for model_name={model_name!r}.")

    sub["target_timestamp"] = pd.to_datetime(sub["target_timestamp"])
    sub["forecast_origin"] = pd.to_datetime(sub["forecast_origin"])

    if test_start_timestamp is not None:
        t_start = pd.Timestamp(test_start_timestamp)
        if (sub["target_timestamp"] >= t_start).any():
            bad_ts = sub.loc[sub["target_timestamp"] >= t_start, "target_timestamp"].min()
            raise ValueError(
                f"Calibration leakage detected: calibration target {bad_ts} >= test_start {t_start}."
            )

    quantiles_by_cov: dict[str, dict[str, float]] = {f"{c:.2f}": {} for c in coverage_levels}
    sample_counts: dict[str, int] = {}

    for h in range(1, horizon + 1):
        h_df = sub[sub["horizon"] == h]
        if h_df.empty:
            raise ValueError(f"Missing calibration samples for model={model_name!r}, horizon={h}.")
        abs_res = np.abs(
            h_df["actual_demand"].to_numpy(dtype=np.float64)
            - h_df["predicted_demand"].to_numpy(dtype=np.float64)
        )
        sample_counts[str(h)] = int(abs_res.size)
        for c in coverage_levels:
            q_h = compute_finite_sample_conformal_quantile(
                abs_res, coverage=float(c), min_samples=min_samples_per_horizon
            )
            quantiles_by_cov[f"{c:.2f}"][str(h)] = round(q_h, 4)

    return CalibrationArtifact(
        model_name=model_name,
        model_version=str(sub["model_version"].iloc[0]),
        target_unit=str(sub["target_unit"].iloc[0]),
        calibration_method="split_conformal_absolute_residual",
        quantile_method="finite_sample_conformal",
        calibration_split=calibration_split,
        calibration_start=sub["target_timestamp"].min().isoformat(),
        calibration_end=sub["target_timestamp"].max().isoformat(),
        calibration_origins=int(sub["forecast_origin"].nunique()),
        horizon=horizon,
        min_samples_per_horizon=min_samples_per_horizon,
        coverage_levels=[float(c) for c in coverage_levels],
        quantiles_by_coverage=quantiles_by_cov,
        sample_counts_by_horizon=sample_counts,
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def save_calibration_artifact(artifact: CalibrationArtifact, calibration_dir: Path) -> Path:
    """Persist CalibrationArtifact to JSON."""
    calibration_dir.mkdir(parents=True, exist_ok=True)
    out_path = calibration_dir / f"{artifact.model_name}_conformal.json"
    out_path.write_text(json.dumps(artifact.to_dict(), indent=2), encoding="utf-8")
    return out_path


def load_calibration_artifact(model_name: str, calibration_dir: Path) -> CalibrationArtifact:
    """Load a persisted CalibrationArtifact from JSON."""
    path = calibration_dir / f"{model_name}_conformal.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Calibration artifact not found for model '{model_name}': {path}"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    return CalibrationArtifact.from_dict(data)
