"""Run reproducible Phase 5 split-conformal uncertainty experiments across all Phase 2 models."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from energicore.features.feature_pipeline import FeatureConfig
from energicore.forecasting.forecasting_pipeline import load_forecasting_config
from energicore.operations.intelligence_engine import build_energy_intelligence_report
from energicore.operations.peak_load import PeakRiskThresholds
from energicore.uncertainty.calibration import (
    fit_horizon_conformal_calibration,
    save_calibration_artifact,
)
from energicore.uncertainty.risk_assessment import (
    assess_forecast_uncertainty_risk,
    fit_uncertainty_risk_thresholds,
)
from energicore.uncertainty.schemas import load_uncertainty_config
from energicore.uncertainty.uncertainty_evaluation import evaluate_model_uncertainty
from energicore.uncertainty.prediction_intervals import apply_conformal_intervals


def main() -> int:
    u_cfg = load_uncertainty_config(project_root=PROJECT_ROOT)
    f_cfg = load_forecasting_config(project_root=PROJECT_ROOT)

    splits = json.loads((PROJECT_ROOT / f_cfg["data"]["split_metadata_path"]).read_text(encoding="utf-8"))
    val_fc = pd.read_parquet(PROJECT_ROOT / "data" / "predictions" / "validation_forecasts.parquet")
    test_fc = pd.read_parquet(PROJECT_ROOT / "data" / "predictions" / "test_forecasts.parquet")
    ops_eval = json.loads((PROJECT_ROOT / "reports" / "operations" / "operations_evaluation.json").read_text(encoding="utf-8"))

    pt = ops_eval["peak_thresholds"]
    peak_thresholds = PeakRiskThresholds(
        moderate=float(pt["moderate"]),
        high=float(pt["high"]),
        critical=float(pt["critical"]),
        fitted_on=str(pt["fitted_on"]),
    )

    models = sorted(val_fc["model_name"].unique().tolist())
    test_start = splits["test"]["start"]

    cal_summary: dict[str, Any] = {}
    eval_results: dict[str, Any] = {}
    horizon_results: dict[str, Any] = {}
    comparison_rows: list[dict[str, Any]] = []
    risk_summary: dict[str, Any] = {}
    statuses: dict[str, str] = {}

    for model_name in models:
        try:
            artifact = fit_horizon_conformal_calibration(
                calibration_df=val_fc,
                model_name=model_name,
                coverage_levels=u_cfg.coverage_levels,
                horizon=u_cfg.horizon,
                min_samples_per_horizon=u_cfg.min_samples_per_horizon,
                calibration_split="validation",
                test_start_timestamp=test_start,
            )
            save_calibration_artifact(artifact, u_cfg.calibration_dir)
            cal_summary[model_name] = artifact.to_dict()

            ev = evaluate_model_uncertainty(
                test_forecasts_df=test_fc,
                artifact=artifact,
                coverage_levels=u_cfg.coverage_levels,
                nonnegative=u_cfg.nonnegative_bounds,
                peak_thresholds=peak_thresholds,
                min_regime_samples=u_cfg.min_samples_per_horizon,
            )
            eval_results[model_name] = ev
            horizon_results[model_name] = ev["horizon_by_coverage"]

            # Risk assessment calibrated on validation intervals, applied to test origins
            risk_th = fit_uncertainty_risk_thresholds(
                val_fc,
                artifact,
                coverage=u_cfg.default_coverage_level,
                width_quantiles=u_cfg.risk_width_quantiles,
            )
            test_sub = test_fc[test_fc["model_name"] == model_name]
            test_iv = apply_conformal_intervals(
                test_sub, artifact, coverage=u_cfg.default_coverage_level, nonnegative=u_cfg.nonnegative_bounds
            )
            risk_counts: dict[str, int] = {}
            for _, orig_grp in test_iv.groupby("forecast_origin"):
                r = assess_forecast_uncertainty_risk(orig_grp, artifact, thresholds=risk_th)
                lvl = r["uncertainty_risk_level"]
                risk_counts[lvl] = risk_counts.get(lvl, 0) + 1
            risk_summary[model_name] = {
                "thresholds": risk_th.to_dict(),
                "test_origin_risk_distribution": risk_counts,
            }

            for cov_key, m in ev["overall_by_coverage"].items():
                comparison_rows.append({"model_name": model_name, **m})

            statuses[model_name] = "SUCCESS"
        except Exception as exc:
            statuses[model_name] = f"FAILED: {exc}"

    u_cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat()

    (u_cfg.reports_dir / "calibration_summary.json").write_text(
        json.dumps({"generated_at": generated_at, "models": cal_summary}, indent=2),
        encoding="utf-8",
    )
    (u_cfg.reports_dir / "uncertainty_evaluation.json").write_text(
        json.dumps(
            {
                "generated_at": generated_at,
                "splits": splits,
                "statuses": statuses,
                "risk_summary": risk_summary,
                "models": eval_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (u_cfg.reports_dir / "horizon_metrics.json").write_text(
        json.dumps({"generated_at": generated_at, "horizon_by_model": horizon_results}, indent=2),
        encoding="utf-8",
    )
    (u_cfg.reports_dir / "model_comparison.json").write_text(
        json.dumps({"generated_at": generated_at, "comparison": comparison_rows}, indent=2),
        encoding="utf-8",
    )

    # Sample Energy Intelligence Report with uncertainty at latest timestamp
    df = pd.read_parquet(PROJECT_ROOT / f_cfg["data"]["target_path"])
    feat_cfg = FeatureConfig(
        lags=tuple(f_cfg["features"]["lags"]),
        rolling_windows=tuple(f_cfg["features"]["rolling_windows"]),
        rolling_stats=tuple(f_cfg["features"]["rolling_stats"]),
        include_cyclical=bool(f_cfg["features"]["calendar"]["include_cyclical"]),
        include_annual_cyclical=bool(f_cfg["features"]["calendar"]["include_annual_cyclical"]),
    )
    sample_intel = build_energy_intelligence_report(
        demand_df=df,
        train_end=splits["train"]["end"],
        origin_timestamp=df["timestamp"].max(),
        horizon=24,
        models_dir=PROJECT_ROOT / f_cfg["paths"]["models_dir"],
        feature_config=feat_cfg,
        thresholds=peak_thresholds,
        project_root=PROJECT_ROOT,
        calibration_dir=u_cfg.calibration_dir,
        uncertainty_coverage=u_cfg.default_coverage_level,
    )
    (u_cfg.reports_dir / "sample_uncertainty_report.json").write_text(
        json.dumps(sample_intel, indent=2), encoding="utf-8"
    )

    comp_df = pd.DataFrame(comparison_rows)
    print(comp_df[comp_df["nominal_coverage"] == 0.90][["model_name", "picp", "calibration_error", "mpiw", "nmpiw", "interval_score"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
