"""FastAPI REST endpoints for EnergiCore forecasting, peak load, anomalies, and alerts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException, Query

from energicore.config.settings import get_project_root
from energicore.features.feature_pipeline import FeatureConfig
from energicore.forecasting.forecasting_pipeline import load_forecasting_config
from energicore.operations.intelligence_engine import build_energy_intelligence_report


def create_app(project_root: str | Path | None = None) -> FastAPI:
    """Create a configured FastAPI application for EnergiCore Energy Intelligence."""
    root = Path(project_root).resolve() if project_root else get_project_root()
    app = FastAPI(
        title="EnergiCore Energy Intelligence API",
        version="0.4.0",
        description="Electricity demand forecasting, peak-load risk, anomaly detection, and alerts.",
    )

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
        return {"status": "ok", "service": "energicore-api", "version": "0.4.0"}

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
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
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

    return app


app = create_app()
