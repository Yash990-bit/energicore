"""Phase 9.6 Facility forecast evaluation across horizons (1, 6, 12, 24h) and workload regimes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from energicore.evaluation.metrics import compute_all_metrics


def evaluate_facility_forecasts(
    forecasts_df: pd.DataFrame,
    telemetry_df: pd.DataFrame,
    train_df: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 6, 12, 24),
    min_regime_samples: int = 12,
    unit: str = "kW",
) -> dict[str, Any]:
    """Evaluate facility forecasts across target horizons, peak error, and workload regimes."""
    fc = forecasts_df.copy()
    fc["target_timestamp"] = pd.to_datetime(fc["target_timestamp"])
    fc["forecast_origin"] = pd.to_datetime(fc["forecast_origin"])

    overall = compute_all_metrics(fc["actual_demand"], fc["predicted_demand"], unit=unit)

    by_horizon: dict[str, Any] = {}
    for h in horizons:
        sub = fc[fc["horizon"] == h]
        if sub.empty:
            by_horizon[str(h)] = {"status": "NOT EVALUATED", "n_samples": 0}
        else:
            by_horizon[str(h)] = compute_all_metrics(sub["actual_demand"], sub["predicted_demand"], unit=unit)

    # Peak magnitude & timing error per origin
    peak_errs: list[float] = []
    time_errs: list[float] = []
    for _, grp in fc.groupby("forecast_origin"):
        i_p = int(grp["predicted_demand"].to_numpy().argmax())
        i_a = int(grp["actual_demand"].to_numpy().argmax())
        peak_errs.append(abs(float(grp["predicted_demand"].iloc[i_p]) - float(grp["actual_demand"].iloc[i_a])))
        t_p = pd.Timestamp(grp["target_timestamp"].iloc[i_p])
        t_a = pd.Timestamp(grp["target_timestamp"].iloc[i_a])
        time_errs.append(abs((t_p - t_a).total_seconds()) / 3600.0)

    # Workload regime evaluation using training-derived thresholds only
    tel = telemetry_df.copy()
    tel["timestamp"] = pd.to_datetime(tel["timestamp"])
    tel = tel.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
    if "cpu_utilization" in tel:
        tel["_cpu_delta_1h"] = pd.to_numeric(tel["cpu_utilization"], errors="coerce").diff().abs()
    merged = fc.merge(tel, left_on="target_timestamp", right_on="timestamp", how="left")

    tr_cpu_q33, tr_cpu_q67 = np.nanpercentile(train_df["cpu_utilization"].dropna(), [33.3, 66.7]) if "cpu_utilization" in train_df else (30.0, 70.0)
    tr_gpu_q75 = float(np.nanpercentile(train_df["gpu_utilization"].dropna(), 75)) if "gpu_utilization" in train_df else 75.0
    tr_temp_q75 = float(np.nanpercentile(train_df["ambient_temperature_c"].dropna(), 75)) if "ambient_temperature_c" in train_df else 25.0

    regime_masks: dict[str, pd.Series] = {}
    if "cpu_utilization" in merged:
        regime_masks["low_workload"] = merged["cpu_utilization"] <= tr_cpu_q33
        regime_masks["medium_workload"] = (merged["cpu_utilization"] > tr_cpu_q33) & (merged["cpu_utilization"] <= tr_cpu_q67)
        regime_masks["high_workload"] = merged["cpu_utilization"] > tr_cpu_q67
    if "gpu_utilization" in merged:
        regime_masks["gpu_intensive"] = merged["gpu_utilization"] >= tr_gpu_q75
    if "ambient_temperature_c" in merged:
        regime_masks["cooling_intensive"] = merged["ambient_temperature_c"] >= tr_temp_q75
    if "_cpu_delta_1h" in merged:
        regime_masks["workload_transition"] = merged["_cpu_delta_1h"] >= 10.0

    by_regime: dict[str, Any] = {}
    for rname, mask in regime_masks.items():
        sub = merged.loc[mask.fillna(False)]
        if len(sub) < min_regime_samples:
            by_regime[rname] = {"status": "NOT EVALUATED", "n_samples": int(len(sub)), "min_required": min_regime_samples}
        else:
            m = compute_all_metrics(sub["actual_demand"], sub["predicted_demand"], unit=unit)
            m["status"] = "EVALUATED"
            by_regime[rname] = m

    return {
        "overall": overall,
        "by_horizon": by_horizon,
        "peak_magnitude_mae": round(float(np.mean(peak_errs)), 4) if peak_errs else None,
        "peak_timing_mae_hours": round(float(np.mean(time_errs)), 4) if time_errs else None,
        "by_workload_regime": by_regime,
    }
