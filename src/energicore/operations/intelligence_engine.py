"""Central Energy Intelligence Engine orchestrating forecasts, peaks, anomalies, and alerts."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from energicore.features.feature_pipeline import FeatureConfig
from energicore.forecasting.weather_prediction import generate_weather_aware_forecast
from energicore.operations.alert_engine import AlertEngine
from energicore.operations.anomaly_detection import (
    detect_statistical_anomalies,
    summarize_anomalies,
)
from energicore.operations.forecast_deviation import analyze_forecast_deviations
from energicore.operations.peak_load import (
    PeakRiskThresholds,
    fit_peak_thresholds,
    predict_24h_peak,
)


def build_energy_intelligence_report(
    demand_df: pd.DataFrame,
    train_end: str | pd.Timestamp,
    origin_timestamp: str | pd.Timestamp | None = None,
    horizon: int = 24,
    models_dir: Path | None = None,
    feature_config: FeatureConfig | None = None,
    historical_forecasts_df: pd.DataFrame | None = None,
    thresholds: PeakRiskThresholds | None = None,
    cooldown_hours: int = 6,
    project_root: str | Path | None = None,
    calibration_dir: Path | None = None,
    uncertainty_coverage: float = 0.90,
) -> dict[str, Any]:
    """Generate a unified, traceable Energy Intelligence Report for operators."""
    ts_col = pd.to_datetime(demand_df["timestamp"])
    origin_ts = pd.Timestamp(origin_timestamp) if origin_timestamp is not None else pd.Timestamp(ts_col.max())

    # 1. Fit peak thresholds strictly on training data if not provided
    if thresholds is None:
        train_slice = demand_df[ts_col <= pd.Timestamp(train_end)]
        thresholds = fit_peak_thresholds(train_slice)

    # 2. 24-hour forecast (with explicit weather fallback provenance)
    history_slice = demand_df[ts_col <= origin_ts].copy()
    fc_df = generate_weather_aware_forecast(
        demand_history_df=history_slice,
        origin_timestamp=origin_ts,
        horizon=horizon,
        models_dir=models_dir,
        feature_config=feature_config,
        allow_fallback=True,
        project_root=project_root,
    )

    # 3. 24-hour peak-load intelligence
    peak_pred = predict_24h_peak(
        forecast_df=fc_df,
        history_df=history_slice,
        origin_timestamp=origin_ts,
        thresholds=thresholds,
    )

    # 4. Statistical anomaly detection on recent history (last 30 days up to origin)
    recent_hist = history_slice.tail(24 * 30)
    anomalies = detect_statistical_anomalies(recent_hist)
    anom_summary = summarize_anomalies(anomalies)

    # 5. Forecast deviation summary (if historical backtest forecasts are supplied)
    deviation_summary = (
        analyze_forecast_deviations(historical_forecasts_df)
        if historical_forecasts_df is not None and not historical_forecasts_df.empty
        else {"status": "NOT_EVALUATED", "reason": "No historical forecasts provided."}
    )

    # 6. Explainable alert engine
    engine = AlertEngine(cooldown_hours=cooldown_hours)
    engine.ingest_peak_prediction(peak_pred)
    engine.ingest_anomalies(anomalies)

    fallback_used = bool(fc_df["fallback_used"].iloc[0])
    weather_avail = str(fc_df["weather_feature_availability"].iloc[0])

    # 7. Optional Uncertainty Quantification (backward-compatible extension)
    uncertainty_section: dict[str, Any] = {"status": "UNAVAILABLE", "reason": "No calibration_dir provided."}
    if calibration_dir is not None:
        try:
            from energicore.uncertainty.calibration import load_calibration_artifact
            from energicore.uncertainty.prediction_intervals import apply_conformal_intervals
            from energicore.uncertainty.risk_assessment import assess_forecast_uncertainty_risk

            model_id = str(fc_df["model_name"].iloc[0])
            artifact = load_calibration_artifact(model_id, calibration_dir)
            iv_df = apply_conformal_intervals(fc_df, artifact, coverage=uncertainty_coverage, nonnegative=True)
            risk_info = assess_forecast_uncertainty_risk(iv_df, artifact)

            peak_h = int(peak_pred["predicted_peak_horizon"])
            peak_iv_row = iv_df[iv_df["horizon"] == peak_h].iloc[0]
            max_upper_row = iv_df.loc[iv_df["upper_bound"].idxmax()]

            uncertainty_section = {
                "status": "AVAILABLE",
                "confidence_level": uncertainty_coverage,
                "calibration_method": artifact.calibration_method,
                "risk_assessment": risk_info,
                "peak_uncertainty": {
                    "predicted_peak_horizon": peak_h,
                    "predicted_peak_lower_bound": float(peak_iv_row["lower_bound"]),
                    "predicted_peak_upper_bound": float(peak_iv_row["upper_bound"]),
                    "predicted_peak_interval_width": float(peak_iv_row["interval_width"]),
                    "max_upper_bound_value": float(max_upper_row["upper_bound"]),
                    "max_upper_bound_timestamp": str(max_upper_row["target_timestamp"]),
                },
                "intervals_24h": iv_df[
                    ["target_timestamp", "horizon", "lower_bound", "predicted_demand", "upper_bound", "interval_width"]
                ].assign(target_timestamp=lambda d: d["target_timestamp"].astype(str)).to_dict(orient="records"),
            }
        except Exception as exc:
            uncertainty_section = {"status": "UNAVAILABLE", "reason": str(exc)}

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "system_status": {
            "forecast_origin": origin_ts.isoformat(),
            "latest_observed_demand_kwh": round(float(history_slice["total_consumption"].iloc[-1]), 4),
            "active_alerts_count": len(engine.alerts),
        },
        "demand_outlook_24h": fc_df[
            ["target_timestamp", "horizon", "predicted_demand", "model_name", "target_unit"]
        ].assign(target_timestamp=lambda d: d["target_timestamp"].astype(str)).to_dict(orient="records"),
        "peak_load": peak_pred,
        "peak_thresholds": thresholds.to_dict(),
        "anomalies": {
            "summary": anom_summary,
            "recent_records": [a.to_dict() for a in anomalies[-20:]],
        },
        "forecast_deviations": deviation_summary,
        "alerts": {
            "metrics": engine.metrics(),
            "items": engine.get_alerts(),
        },
        "weather_and_fallback": {
            "weather_feature_availability": weather_avail,
            "fallback_used": fallback_used,
            "experiment_type": str(fc_df["experiment_type"].iloc[0]),
            "fallback_reason": str(fc_df["fallback_reason"].iloc[0]),
        },
        "uncertainty": uncertainty_section,
    }
