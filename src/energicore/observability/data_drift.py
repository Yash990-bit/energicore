"""Statistical data drift monitoring using PSI and two-sample Kolmogorov-Smirnov tests."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    bins: int = 10,
    eps: float = 1e-6,
) -> float | None:
    """Compute Population Stability Index (PSI) with quantile bins fitted on reference."""
    if reference.size == 0 or current.size == 0:
        return None
    if float(np.ptp(reference)) <= 1e-12:
        return None  # Constant reference distribution

    edges = np.unique(np.quantile(reference, np.linspace(0.0, 1.0, bins + 1)))
    if edges.size < 3:
        return None
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    ref_pct = np.maximum(ref_counts / max(reference.size, 1), eps)
    cur_pct = np.maximum(cur_counts / max(current.size, 1), eps)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def detect_feature_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    columns: list[str],
    psi_bins: int = 10,
    psi_warning_threshold: float = 0.10,
    psi_drift_threshold: float = 0.25,
    ks_alpha: float = 0.01,
    min_samples: int = 30,
) -> dict[str, Any]:
    """Evaluate feature drift between a historical reference window and a current window."""
    results: dict[str, Any] = {}
    overall_status = "NO_DRIFT"

    for col in columns:
        if col not in reference_df.columns or col not in current_df.columns:
            results[col] = {"status": "UNAVAILABLE", "reason": "Column missing."}
            continue

        ref_raw = pd.to_numeric(reference_df[col], errors="coerce").to_numpy(dtype=np.float64)
        cur_raw = pd.to_numeric(current_df[col], errors="coerce").to_numpy(dtype=np.float64)
        ref_finite = ref_raw[np.isfinite(ref_raw)]
        cur_finite = cur_raw[np.isfinite(cur_raw)]

        if ref_finite.size < min_samples or cur_finite.size < min_samples:
            results[col] = {
                "status": "INSUFFICIENT_DATA",
                "reference_n": int(ref_finite.size),
                "current_n": int(cur_finite.size),
                "min_required": min_samples,
            }
            continue

        if float(np.ptp(ref_finite)) <= 1e-12:
            results[col] = {
                "status": "CONSTANT_REFERENCE",
                "reference_n": int(ref_finite.size),
                "current_n": int(cur_finite.size),
            }
            continue

        psi = compute_psi(ref_finite, cur_finite, bins=psi_bins)
        ks_res = ks_2samp(ref_finite, cur_finite)
        ks_stat = float(ks_res.statistic)
        ks_pval = float(ks_res.pvalue)

        if psi is not None and psi >= psi_drift_threshold:
            col_status = "DRIFT_DETECTED"
            overall_status = "DRIFT_DETECTED"
        elif (psi is not None and psi >= psi_warning_threshold) or ks_pval < ks_alpha:
            col_status = "WARNING"
            if overall_status == "NO_DRIFT":
                overall_status = "WARNING"
        else:
            col_status = "NO_DRIFT"

        results[col] = {
            "status": col_status,
            "reference_n": int(ref_finite.size),
            "current_n": int(cur_finite.size),
            "reference_mean": round(float(np.mean(ref_finite)), 4),
            "current_mean": round(float(np.mean(cur_finite)), 4),
            "psi": round(psi, 4) if psi is not None else None,
            "ks_statistic": round(ks_stat, 4),
            "ks_pvalue": round(ks_pval, 6),
        }

    return {
        "overall_status": overall_status,
        "features": results,
    }
