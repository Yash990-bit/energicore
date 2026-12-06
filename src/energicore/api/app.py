"""FastAPI REST endpoints for EnergiCore forecasting, peak load, anomalies, and alerts."""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Response

from energicore.config.settings import get_project_root
from energicore.features.feature_pipeline import FeatureConfig
from energicore.forecasting.forecasting_pipeline import load_forecasting_config
from energicore.observability.config import load_observability_config
from energicore.observability.health import (
    check_detailed_health,
    check_liveness,
    check_readiness,
)
from energicore.observability.metrics import ObservabilityMetrics
from energicore.observability.middleware import ObservabilityMiddleware
from energicore.observability.tracing import init_tracing, traced_operation
from energicore.operations.intelligence_engine import build_energy_intelligence_report


def create_app(project_root: str | Path | None = None) -> FastAPI:
    """Create a configured FastAPI application for EnergiCore Energy Intelligence."""
    root = Path(project_root).resolve() if project_root else get_project_root()

    try:
        obs_cfg = load_observability_config(project_root=root)
    except FileNotFoundError:
        obs_cfg = None

    if obs_cfg is None or obs_cfg.tracing_enabled:
        init_tracing(
            service_name=obs_cfg.service_name if obs_cfg else "energicore",
            service_version=obs_cfg.service_version if obs_cfg else "0.6.0",
            environment=obs_cfg.environment if obs_cfg else "development",
        )

    metrics = ObservabilityMetrics()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield

    app = FastAPI(
        title="EnergiCore Energy Intelligence API",
        version="0.6.0",
        description="Electricity demand forecasting, peak-load risk, anomaly detection, uncertainty, and observability.",
        lifespan=lifespan,
    )
    app.add_middleware(ObservabilityMiddleware, metrics=metrics)
    app.state.metrics = metrics

    def _load_context() -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any], FeatureConfig]:
        try:
            f_cfg = load_forecasting_config(project_root=root)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail="Forecasting configuration unavailable.") from exc

        target_path = root / f_cfg["data"]["target_path"]
        split_path = root / f_cfg["data"]["split_metadata_path"]
        if not target_path.exists() or not split_path.exists():
            raise HTTPException(status_code=503, detail="Processed demand dataset unavailable.")

        df = pd.read_parquet(target_path)
        splits = json.loads(split_path.read_text(encoding="utf-8"))
        feat_cfg = FeatureConfig(
            lags=tuple(f_cfg["features"]["lags"]),
            rolling_windows=tuple(f_cfg["features"]["rolling_windows"]),
            rolling_stats=tuple(f_cfg["features"]["rolling_stats"]),
            include_cyclical=bool(f_cfg["features"]["calendar"]["include_cyclical"]),
            include_annual_cyclical=bool(f_cfg["features"]["calendar"]["include_annual_cyclical"]),
        )
        return df, splits, f_cfg, feat_cfg

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "energicore-api", "version": "0.6.0"}

    @app.get("/health/live")
    def health_live() -> dict[str, str]:
        return check_liveness()

    @app.get("/health/ready")
    def health_ready() -> dict[str, Any]:
        ready, payload = check_readiness(root)
        if not ready:
            raise HTTPException(status_code=503, detail=payload)
        return payload

    @app.get("/health/detailed")
    def health_detailed() -> dict[str, Any]:
        return check_detailed_health(root)

    @app.get("/observability/metrics")
    def observability_metrics() -> Response:
        return Response(content=metrics.render_prometheus(), media_type="text/plain; version=0.0.4")

    @app.get("/observability/status")
    def observability_status() -> dict[str, Any]:
        return {
            "observability_enabled": obs_cfg.enabled if obs_cfg else True,
            "tracing_enabled": obs_cfg.tracing_enabled if obs_cfg else True,
            "metrics_enabled": obs_cfg.metrics_enabled if obs_cfg else True,
            "environment": obs_cfg.environment if obs_cfg else "development",
            "metrics_snapshot": metrics.summary_snapshot(),
        }

    @app.get("/monitoring/models")
    def monitoring_models() -> dict[str, Any]:
        p = root / "reports" / "observability" / "model_monitoring_summary.json"
        if not p.exists():
            raise HTTPException(status_code=404, detail="Model monitoring summary not found.")
        return json.loads(p.read_text(encoding="utf-8"))

    @app.get("/monitoring/drift")
    def monitoring_drift() -> dict[str, Any]:
        p = root / "reports" / "observability" / "drift_evaluation.json"
        if not p.exists():
            raise HTTPException(status_code=404, detail="Drift evaluation summary not found.")
        return json.loads(p.read_text(encoding="utf-8"))

    @app.get("/monitoring/forecast-reliability")
    def monitoring_forecast_reliability() -> dict[str, Any]:
        p = root / "reports" / "observability" / "reliability_summary.json"
        if not p.exists():
            raise HTTPException(status_code=404, detail="Forecast reliability summary not found.")
        return json.loads(p.read_text(encoding="utf-8"))

    @app.get("/energy/intelligence")
    def get_intelligence(
        horizon: int = Query(default=24, ge=1, le=24),
        origin: str | None = Query(default=None),
    ) -> dict[str, Any]:
        df, splits, f_cfg, feat_cfg = _load_context()
        try:
            return build_energy_intelligence_report(
                demand_df=df,
                train_end=splits["train"]["end"],
                origin_timestamp=origin,
                horizon=horizon,
                models_dir=root / f_cfg["paths"]["models_dir"],
                feature_config=feat_cfg,
                project_root=root,
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/energy/forecast")
    def get_forecast(
        horizon: int = Query(default=24, ge=1, le=24),
        origin: str | None = Query(default=None),
    ) -> dict[str, Any]:
        report = get_intelligence(horizon=horizon, origin=origin)
        return {
            "forecast_origin": report["system_status"]["forecast_origin"],
            "weather_and_fallback": report["weather_and_fallback"],
            "forecasts": report["demand_outlook_24h"],
        }

    @app.get("/energy/peak")
    def get_peak(
        horizon: int = Query(default=24, ge=1, le=24),
        origin: str | None = Query(default=None),
    ) -> dict[str, Any]:
        report = get_intelligence(horizon=horizon, origin=origin)
        return {
            "peak_load": report["peak_load"],
            "thresholds": report["peak_thresholds"],
            "weather_and_fallback": report["weather_and_fallback"],
        }

    @app.get("/energy/anomalies")
    def get_anomalies(
        horizon: int = Query(default=24, ge=1, le=24),
        limit: int = Query(default=20, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        report = get_intelligence(horizon=horizon, origin=None)
        items = report["anomalies"]["recent_records"]
        return {
            "summary": report["anomalies"]["summary"],
            "total_returned": len(items[offset : offset + limit]),
            "offset": offset,
            "limit": limit,
            "items": items[offset : offset + limit],
        }

    @app.get("/energy/alerts")
    def get_alerts(
        horizon: int = Query(default=24, ge=1, le=24),
        status: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        report = get_intelligence(horizon=horizon, origin=None)
        items = report["alerts"]["items"]
        if status is not None:
            items = [a for a in items if a["status"] == status.upper()]
        return {
            "metrics": report["alerts"]["metrics"],
            "total": len(items),
            "offset": offset,
            "limit": limit,
            "items": items[offset : offset + limit],
        }

    @app.get("/energy/metrics")
    def get_metrics() -> dict[str, Any]:
        comp_csv = root / "reports" / "model_comparison" / "model_comparison.csv"
        ops_json = root / "reports" / "operations" / "operations_evaluation.json"
        out: dict[str, Any] = {}
        if comp_csv.exists():
            out["forecasting_comparison"] = pd.read_csv(comp_csv).to_dict(orient="records")
        if ops_json.exists():
            out["operations_evaluation"] = json.loads(ops_json.read_text(encoding="utf-8"))
        if not out:
            raise HTTPException(status_code=404, detail="No evaluation metrics artifacts found.")
        return out

    @app.get("/energy/forecast/uncertainty")
    def get_forecast_uncertainty(
        horizon: int = Query(default=24, ge=1, le=24),
        coverage: float = Query(default=0.90, gt=0.0, lt=1.0),
        model: str = Query(default="lightgbm_direct"),
        origin: str | None = Query(default=None),
    ) -> dict[str, Any]:
        from energicore.forecasting.prediction import generate_forecast
        from energicore.uncertainty.calibration import load_calibration_artifact
        from energicore.uncertainty.prediction_intervals import apply_conformal_intervals
        from energicore.uncertainty.risk_assessment import assess_forecast_uncertainty_risk

        df, _, f_cfg, feat_cfg = _load_context()
        cal_dir = root / "models" / "metadata" / "uncertainty"
        try:
            artifact = load_calibration_artifact(model, cal_dir)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"Calibration artifact unavailable for model '{model}'.",
            ) from exc

        t0 = time.perf_counter()
        with traced_operation(
            "forecast.uncertainty",
            attributes={
                "forecast.model": model,
                "forecast.horizon": horizon,
                "forecast.uncertainty_enabled": True,
                "operation.type": "uncertainty_forecast",
            },
        ):
            try:
                fc_df = generate_forecast(
                    history_df=df,
                    origin_timestamp=origin,
                    horizon=horizon,
                    model_name=model,
                    models_dir=root / f_cfg["paths"]["models_dir"],
                    feature_config=feat_cfg,
                    timestamp_column=f_cfg["data"]["timestamp_column"],
                    target_column=f_cfg["data"]["target_column"],
                    target_unit=f_cfg["data"]["target_unit"],
                )
                iv_df = apply_conformal_intervals(fc_df, artifact, coverage=coverage, nonnegative=True)
                metrics.record_forecast_execution(
                    model=model,
                    duration_s=time.perf_counter() - t0,
                    success=True,
                    mean_interval_width=float(iv_df["interval_width"].mean()),
                )
            except (KeyError, ValueError) as exc:
                metrics.record_forecast_execution(model=model, duration_s=time.perf_counter() - t0, success=False)
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except FileNotFoundError as exc:
                metrics.record_forecast_execution(model=model, duration_s=time.perf_counter() - t0, success=False)
                raise HTTPException(status_code=503, detail=f"Model artifact unavailable for '{model}'.") from exc

        risk = assess_forecast_uncertainty_risk(iv_df, artifact)
        return {
            "forecast_origin": str(iv_df["forecast_origin"].iloc[0]),
            "model_name": model,
            "model_version": artifact.model_version,
            "confidence_level": coverage,
            "calibration_metadata": {
                "method": artifact.calibration_method,
                "quantile_method": artifact.quantile_method,
                "calibration_origins": artifact.calibration_origins,
                "calibration_start": artifact.calibration_start,
                "calibration_end": artifact.calibration_end,
            },
            "risk_assessment": risk,
            "forecasts": iv_df[
                [
                    "target_timestamp",
                    "horizon",
                    "lower_bound",
                    "predicted_demand",
                    "upper_bound",
                    "interval_width",
                    "conformal_quantile",
                ]
            ]
            .assign(target_timestamp=lambda d: d["target_timestamp"].astype(str))
            .to_dict(orient="records"),
        }

    @app.get("/energy/uncertainty/metrics")
    def get_uncertainty_metrics() -> dict[str, Any]:
        eval_json = root / "reports" / "uncertainty" / "uncertainty_evaluation.json"
        if not eval_json.exists():
            raise HTTPException(status_code=404, detail="Uncertainty evaluation report not found.")
        return json.loads(eval_json.read_text(encoding="utf-8"))

    def _load_phase7_report(filename: str) -> dict[str, Any]:
        report_path = root / "reports" / "phase_7" / filename
        if not report_path.exists():
            raise HTTPException(status_code=404, detail=f"Phase 7 report '{filename}' not found.")
        return json.loads(report_path.read_text(encoding="utf-8"))

    @app.get("/validation/status")
    def validation_status() -> dict[str, Any]:
        return _load_phase7_report("phase_7_acceptance_audit.json")

    @app.get("/validation/datasets")
    def validation_datasets() -> dict[str, Any]:
        return _load_phase7_report("external_dataset_summary.json")

    @app.get("/validation/summary")
    def validation_summary() -> dict[str, Any]:
        return _load_phase7_report("cross_dataset_benchmark.json")

    @app.get("/validation/robustness")
    def validation_robustness() -> dict[str, Any]:
        return _load_phase7_report("robustness_evaluation.json")

    @app.get("/validation/reliability")
    def validation_reliability() -> dict[str, Any]:
        return _load_phase7_report("external_uncertainty_evaluation.json")

    @app.get("/validation/peak-performance")
    def validation_peak_performance() -> dict[str, Any]:
        return _load_phase7_report("peak_evaluation.json")

    return app


app = create_app()
