"""Forecast reliability monitoring integrating Phase 5 conformal uncertainty metrics."""

from __future__ import annotations

from typing import Any

from energicore.uncertainty.schemas import CalibrationArtifact


def assess_forecast_reliability(
    artifact: CalibrationArtifact | None,
    uncertainty_eval_result: dict[str, Any] | None = None,
    nominal_coverage: float = 0.90,
    max_coverage_error_warning: float = 0.10,
    max_coverage_error_degraded: float = 0.20,
    min_samples: int = 30,
) -> dict[str, Any]:
    """Classify forecast uncertainty reliability (HEALTHY / WARNING / DEGRADED / UNAVAILABLE / INSUFFICIENT_DATA)."""
    if artifact is None:
        return {
            "status": "UNAVAILABLE",
            "reason": "Calibration artifact missing.",
        }

    min_cal = min(artifact.sample_counts_by_horizon.values()) if artifact.sample_counts_by_horizon else 0
    if min_cal < min_samples:
        return {
            "status": "INSUFFICIENT_DATA",
            "reason": f"Calibration samples per horizon ({min_cal}) < {min_samples}.",
            "min_calibration_samples": int(min_cal),
        }

    cov_key = f"{nominal_coverage:.2f}"
    if uncertainty_eval_result is None:
        return {
            "status": "HEALTHY",
            "reason": "Calibration artifact valid; no delayed test coverage evaluation attached.",
            "calibration_origins": artifact.calibration_origins,
            "min_calibration_samples": int(min_cal),
        }

    overall = uncertainty_eval_result.get("overall_by_coverage", {}).get(cov_key)
    if not overall:
        return {
            "status": "UNAVAILABLE",
            "reason": f"No evaluation metrics for nominal coverage {cov_key}.",
        }

    cal_err = float(overall["calibration_error"])
    if cal_err >= max_coverage_error_degraded:
        status = "DEGRADED"
        reason = f"Calibration error ({cal_err:.4f}) >= degraded threshold ({max_coverage_error_degraded:.2f})."
    elif cal_err >= max_coverage_error_warning:
        status = "WARNING"
        reason = f"Calibration error ({cal_err:.4f}) >= warning threshold ({max_coverage_error_warning:.2f})."
    else:
        status = "HEALTHY"
        reason = f"Calibration error ({cal_err:.4f}) within acceptable tolerance (< {max_coverage_error_warning:.2f})."

    return {
        "status": status,
        "reason": reason,
        "nominal_coverage": nominal_coverage,
        "empirical_picp": overall["picp"],
        "calibration_error": cal_err,
        "mpiw": overall["mpiw"],
        "interval_score": overall["interval_score"],
        "calibration_origins": artifact.calibration_origins,
    }
