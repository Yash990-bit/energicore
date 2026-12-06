"""Horizon-wise and peak-regime uncertainty evaluation on held-out test forecasts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from energicore.operations.peak_load import PeakRiskThresholds
from energicore.uncertainty.prediction_intervals import apply_conformal_intervals
from energicore.uncertainty.schemas import CalibrationArtifact
from energicore.uncertainty.uncertainty_metrics import compute_all_uncertainty_metrics


def evaluate_model_uncertainty(
    test_forecasts_df: pd.DataFrame,
    artifact: CalibrationArtifact,
    coverage_levels: tuple[float, ...] | list[float] = (0.80, 0.90, 0.95),
    nonnegative: bool = True,
    peak_thresholds: PeakRiskThresholds | None = None,
    min_regime_samples: int = 30,
) -> dict[str, Any]:
    """Evaluate conformal prediction intervals on held-out test forecasts."""
    sub = test_forecasts_df[test_forecasts_df["model_name"] == artifact.model_name].copy()
    if sub.empty:
        raise ValueError(f"No test forecasts found for model_name={artifact.model_name!r}.")

    sub["target_timestamp"] = pd.to_datetime(sub["target_timestamp"])
    sub["forecast_origin"] = pd.to_datetime(sub["forecast_origin"])

    overall_by_cov: dict[str, Any] = {}
    horizon_by_cov: dict[str, list[dict[str, Any]]] = {}
    regime_by_cov: dict[str, dict[str, Any]] = {}

    for cov in coverage_levels:
        cov_key = f"{cov:.2f}"
        iv_df = apply_conformal_intervals(sub, artifact, coverage=float(cov), nonnegative=nonnegative)
        iv_df["is_covered"] = (
            (iv_df["actual_demand"] >= iv_df["lower_bound"])
            & (iv_df["actual_demand"] <= iv_df["upper_bound"])
        )

        overall_by_cov[cov_key] = compute_all_uncertainty_metrics(
            iv_df["actual_demand"],
            iv_df["lower_bound"],
            iv_df["upper_bound"],
            nominal_coverage=float(cov),
            unit=artifact.target_unit,
        )

        # Horizon-wise metrics (h = 1..24)
        h_rows: list[dict[str, Any]] = []
        for h, grp in iv_df.groupby("horizon"):
            hm = compute_all_uncertainty_metrics(
                grp["actual_demand"],
                grp["lower_bound"],
                grp["upper_bound"],
                nominal_coverage=float(cov),
                unit=artifact.target_unit,
            )
            h_rows.append({"horizon": int(h), **hm})
        horizon_by_cov[cov_key] = sorted(h_rows, key=lambda r: r["horizon"])

        # Peak-regime evaluation using verified Phase 4 thresholds
        if peak_thresholds is not None:
            actual = iv_df["actual_demand"].to_numpy(dtype=np.float64)
            regime = np.where(
                actual >= peak_thresholds.critical,
                "CRITICAL",
                np.where(
                    actual >= peak_thresholds.high,
                    "HIGH",
                    np.where(actual >= peak_thresholds.moderate, "MODERATE", "LOW"),
                ),
            )
            iv_df["demand_regime"] = regime
            reg_out: dict[str, Any] = {}
            for reg_name in ["LOW", "MODERATE", "HIGH", "CRITICAL"]:
                r_grp = iv_df[iv_df["demand_regime"] == reg_name]
                if len(r_grp) < min_regime_samples:
                    reg_out[reg_name] = {
                        "status": "INSUFFICIENT_SAMPLES",
                        "n_samples": int(len(r_grp)),
                        "min_required": min_regime_samples,
                    }
                else:
                    rm = compute_all_uncertainty_metrics(
                        r_grp["actual_demand"],
                        r_grp["lower_bound"],
                        r_grp["upper_bound"],
                        nominal_coverage=float(cov),
                        unit=artifact.target_unit,
                    )
                    reg_out[reg_name] = {"status": "EVALUATED", **rm}
            regime_by_cov[cov_key] = reg_out

    return {
        "model_name": artifact.model_name,
        "model_version": artifact.model_version,
        "calibration_method": artifact.calibration_method,
        "quantile_method": artifact.quantile_method,
        "calibration_origins": artifact.calibration_origins,
        "test_origins": int(sub["forecast_origin"].nunique()),
        "test_start": sub["target_timestamp"].min().isoformat(),
        "test_end": sub["target_timestamp"].max().isoformat(),
        "overall_by_coverage": overall_by_cov,
        "horizon_by_coverage": horizon_by_cov,
        "regime_by_coverage": regime_by_cov,
    }
