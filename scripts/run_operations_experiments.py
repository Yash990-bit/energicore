"""Run reproducible Phase 4 experiments (peak load, anomaly detection, deviation, alerts)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from energicore.features.feature_pipeline import FeatureConfig
from energicore.forecasting.forecasting_pipeline import load_forecasting_config
from energicore.operations.alert_engine import AlertEngine
from energicore.operations.anomaly_detection import (
    IsolationForestAnomalyDetector,
    detect_residual_anomalies,
    detect_statistical_anomalies,
    summarize_anomalies,
)
from energicore.operations.forecast_deviation import analyze_forecast_deviations
from energicore.operations.intelligence_engine import build_energy_intelligence_report
from energicore.operations.peak_load import evaluate_peak_predictions, fit_peak_thresholds


def main() -> int:
    ops_cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "operations_config.yaml").read_text(encoding="utf-8"))["operations"]
    f_cfg = load_forecasting_config(project_root=PROJECT_ROOT)

    df = pd.read_parquet(PROJECT_ROOT / f_cfg["data"]["target_path"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    splits = json.loads((PROJECT_ROOT / f_cfg["data"]["split_metadata_path"]).read_text(encoding="utf-8"))

    val_fc = pd.read_parquet(PROJECT_ROOT / "data" / "predictions" / "validation_forecasts.parquet")
    test_fc = pd.read_parquet(PROJECT_ROOT / "data" / "predictions" / "test_forecasts.parquet")

    tr_end = pd.Timestamp(splits["train"]["end"])
    va_start = pd.Timestamp(splits["validation"]["start"])
    va_end = pd.Timestamp(splits["validation"]["end"])
    te_start = pd.Timestamp(splits["test"]["start"])

    train_df = df[df["timestamp"] <= tr_end].copy()
    val_df = df[(df["timestamp"] >= va_start) & (df["timestamp"] <= va_end)].copy()
    test_df = df[df["timestamp"] >= te_start].copy()

    # 1. Peak-load thresholds (fitted strictly on training split) & evaluation
    q = ops_cfg["peak_load"]["risk_quantiles"]
    thresholds = fit_peak_thresholds(
        train_df,
        moderate_q=float(q["moderate"]),
        high_q=float(q["high"]),
        critical_q=float(q["critical"]),
    )

    peak_eval: dict[str, Any] = {}
    for split_name, fc_all in [("validation", val_fc), ("test", test_fc)]:
        peak_eval[split_name] = {}
        for model_name in ["timesfm_2p5_200m", "lightgbm_direct", "seasonal_naive_24h"]:
            sub = fc_all[fc_all["model_name"] == model_name]
            peak_eval[split_name][model_name] = evaluate_peak_predictions(
                sub, df, high_threshold_kwh=thresholds.high, recent_window_hours=24
            )

    # 2. Anomaly Detection Comparison (Statistical MAD vs Residual MAD vs IsolationForest)
    ad_cfg = ops_cfg["anomaly_detection"]
    stat_test = detect_statistical_anomalies(
        test_df,
        window_hours=int(ad_cfg["rolling_window_hours"]),
        z_threshold=float(ad_cfg["mad_z_threshold"]),
        persistent_consecutive_hours=int(ad_cfg["persistent_consecutive_hours"]),
    )

    val_lgb_fc = val_fc[val_fc["model_name"] == "lightgbm_direct"]
    test_lgb_fc = test_fc[test_fc["model_name"] == "lightgbm_direct"]
    resid_test = detect_residual_anomalies(
        test_lgb_fc,
        reference_residuals=val_lgb_fc["residual"],
        z_threshold=float(ad_cfg["residual_z_threshold"]),
        source_ref="test_forecasts.parquet (lightgbm_direct)",
    )

    iso = IsolationForestAnomalyDetector(
        contamination=float(ad_cfg["isolation_forest"]["contamination"]),
        n_estimators=int(ad_cfg["isolation_forest"]["n_estimators"]),
        random_seed=int(ops_cfg["random_seed"]),
    ).fit(train_df)
    iso_test = iso.detect(test_df)

    # 3. Forecast Deviation Analysis
    dev_cfg = ops_cfg["forecast_deviation"]
    deviations = {
        "validation_lightgbm_direct": analyze_forecast_deviations(
            val_lgb_fc,
            warning_pct=float(dev_cfg["deviation_warning_pct"]),
            critical_pct=float(dev_cfg["deviation_critical_pct"]),
        ),
        "test_lightgbm_direct": analyze_forecast_deviations(
            test_lgb_fc,
            warning_pct=float(dev_cfg["deviation_warning_pct"]),
            critical_pct=float(dev_cfg["deviation_critical_pct"]),
        ),
    }

    # 4. Alert Engine deduplication check on test anomalies
    alert_engine = AlertEngine(cooldown_hours=int(ops_cfg["alerts"]["cooldown_hours"]))
    alert_engine.ingest_anomalies(stat_test)

    # 5. Unified Energy Intelligence Report at latest timestamp
    feat_cfg = FeatureConfig(
        lags=tuple(f_cfg["features"]["lags"]),
        rolling_windows=tuple(f_cfg["features"]["rolling_windows"]),
        rolling_stats=tuple(f_cfg["features"]["rolling_stats"]),
        include_cyclical=bool(f_cfg["features"]["calendar"]["include_cyclical"]),
        include_annual_cyclical=bool(f_cfg["features"]["calendar"]["include_annual_cyclical"]),
    )
    intel_report = build_energy_intelligence_report(
        demand_df=df,
        train_end=tr_end,
        origin_timestamp=df["timestamp"].max(),
        horizon=24,
        models_dir=PROJECT_ROOT / f_cfg["paths"]["models_dir"],
        feature_config=feat_cfg,
        historical_forecasts_df=test_lgb_fc,
        thresholds=thresholds,
        cooldown_hours=int(ops_cfg["alerts"]["cooldown_hours"]),
        project_root=PROJECT_ROOT,
    )

    reports_dir = PROJECT_ROOT / ops_cfg["paths"]["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)

    eval_summary = {
        "peak_thresholds": thresholds.to_dict(),
        "peak_evaluation": peak_eval,
        "anomaly_detection_test_descriptive": {
            "statistical_rolling_mad": summarize_anomalies(stat_test),
            "forecast_residual_mad_lgb": summarize_anomalies(resid_test),
            "isolation_forest": summarize_anomalies(iso_test),
        },
        "forecast_deviations": deviations,
        "alert_engine_test_metrics": alert_engine.metrics(),
    }
    (reports_dir / "operations_evaluation.json").write_text(
        json.dumps(eval_summary, indent=2), encoding="utf-8"
    )
    (reports_dir / "sample_intelligence_report.json").write_text(
        json.dumps(intel_report, indent=2), encoding="utf-8"
    )

    print("Saved operations_evaluation.json and sample_intelligence_report.json")
    print("Test Peak Eval (lightgbm_direct):", peak_eval["test"]["lightgbm_direct"])
    print("Test Peak Eval (timesfm_2p5_200m):", peak_eval["test"]["timesfm_2p5_200m"])
    print("Test Anomalies (rolling MAD):", summarize_anomalies(stat_test)["total_anomalies"])
    print("Test Anomalies (residual MAD):", summarize_anomalies(resid_test)["total_anomalies"])
    print("Test Anomalies (IsolationForest):", summarize_anomalies(iso_test)["total_anomalies"])
    print("Alert Engine Metrics:", alert_engine.metrics())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
