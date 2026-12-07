"""FastAPI REST endpoints for EnergiCore forecasting, peak load, anomalies, and alerts."""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware

from energicore.api.schemas import (
    DecisionReviewCreateRequest,
    ForecastRunRequest,
    IngestionRequest,
    ModelPromoteRequest,
    ModelRegisterRequest,
    OperatorActionRequest,
    TelemetryForecastRequest,
    TelemetryValidateRequest,
)
from energicore.api.security import RequestHardeningMiddleware
from energicore.config.runtime import load_runtime_config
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
    runtime_cfg = load_runtime_config(project_root=root)

    try:
        obs_cfg = load_observability_config(project_root=root)
    except FileNotFoundError:
        obs_cfg = None

    if obs_cfg is None or obs_cfg.tracing_enabled:
        init_tracing(
            service_name=obs_cfg.service_name if obs_cfg else "energicore",
            service_version=obs_cfg.service_version if obs_cfg else "0.6.0",
            environment=runtime_cfg.environment,
        )

    metrics = ObservabilityMetrics()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            from energicore.operations.orchestration import ForecastOrchestrator

            state_path = Path(runtime_cfg.state_dir)
            if not state_path.is_absolute():
                state_path = root / state_path
            if state_path.exists():
                ForecastOrchestrator(state_dir=state_path, project_root=root).recover_stale_running_runs(
                    timeout_seconds=float(runtime_cfg.stale_run_timeout_seconds)
                )
        except Exception:
            pass
        try:
            yield
        finally:
            pool = getattr(_app.state, "forecast_worker_pool", None)
            if pool is not None:
                pool.shutdown()

    app = FastAPI(
        title="EnergiCore Energy Intelligence API",
        version="0.6.0",
        description="Electricity demand forecasting, peak-load risk, anomaly detection, uncertainty, and observability.",
        lifespan=lifespan,
    )
    app.add_middleware(ObservabilityMiddleware, metrics=metrics)
    app.add_middleware(RequestHardeningMiddleware, config=runtime_cfg)
    if runtime_cfg.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(runtime_cfg.cors_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Request-ID"],
        )
    from energicore.operations.orchestration import IsolatedForecastWorkerPool

    app.state.metrics = metrics
    app.state.runtime_config = runtime_cfg
    app.state.forecast_worker_pool = IsolatedForecastWorkerPool(max_workers=2)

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
        payload = check_detailed_health(root)
        payload["runtime_config"] = runtime_cfg.redacted_summary()
        return payload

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

    # ---- Phase 8 Operational Endpoints (Read/Write separated, typed Pydantic schemas) ----

    def _ops_dir() -> Path:
        return root / "data" / "operations"

    from energicore.forecasting.moving_average import MovingAverageForecaster
    from energicore.forecasting.naive import NaiveForecaster
    from energicore.forecasting.seasonal_naive import SeasonalNaiveForecaster
    from energicore.operations.decision_review import DecisionReviewStore, OperatorAction
    from energicore.operations.drift_monitor import DriftEventStore
    from energicore.operations.fallback_policy import FallbackPolicyManager
    from energicore.operations.ingestion import ingest_demand_dataframe, read_ingestion_ledger
    from energicore.operations.model_registry import ModelRegistryStore, ModelStatus
    from energicore.operations.orchestration import DuplicateRunError, ForecastOrchestrator

    @app.post("/ops/ingestion/validate")
    def ops_ingestion_validate(payload: IngestionRequest) -> dict[str, Any]:
        ops_dir = _ops_dir()
        raw_df = pd.DataFrame(payload.records)
        _, report = ingest_demand_dataframe(
            raw_df=raw_df,
            dataset_id=payload.dataset_id,
            series_id=payload.series_id,
            source=payload.source,
            timestamp_col="timestamp",
            value_col="demand",
            unit=payload.unit,
            expected_unit=payload.expected_unit,
            max_staleness_hours=payload.max_staleness_hours,
            ledger_path=ops_dir / "ingestion_ledger.json",
        )
        metrics.ingestion_events_total.labels(dataset=payload.dataset_id, status=report.status).inc()
        if report.data_freshness_hours is not None:
            metrics.data_freshness_hours.labels(dataset=payload.dataset_id).set(report.data_freshness_hours)
        return report.to_dict()

    @app.get("/ops/ingestion/status")
    def ops_ingestion_status(limit: int = Query(default=20, ge=1, le=200), offset: int = Query(default=0, ge=0)) -> dict[str, Any]:
        ledger = read_ingestion_ledger(_ops_dir() / "ingestion_ledger.json")
        items = list(reversed(ledger))
        return {"total": len(items), "limit": limit, "offset": offset, "items": items[offset : offset + limit]}

    @app.post("/ops/forecasts/run")
    def ops_forecast_run(payload: ForecastRunRequest) -> dict[str, Any]:
        ops_dir = _ops_dir()
        orch = ForecastOrchestrator(state_dir=ops_dir, project_root=root)
        fb_mgr = FallbackPolicyManager(
            policy_name="validated_hierarchy_v1",
            preferred_models=["seasonal_naive_24h", "seasonal_naive_168h", "moving_average_24h", "naive"],
            events_path=ops_dir / "fallback_events.json",
        )
        df = pd.DataFrame(payload.records)
        if "timestamp" not in df.columns or "demand" not in df.columns:
            raise HTTPException(status_code=400, detail="Records must contain 'timestamp' and 'demand'.")
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(None)
        origin_ts = pd.Timestamp(payload.forecast_origin)
        if origin_ts.tzinfo is not None:
            origin_ts = origin_ts.tz_convert(None)

        try:
            run_rec = orch.queue_run(
                dataset_id=payload.dataset_id,
                model_id=payload.model_id,
                model_version="1.0.0",
                data_snapshot_id=f"api_{len(df)}",
                forecast_origin=payload.forecast_origin,
                horizon=payload.horizon,
                config={"horizon": payload.horizon, "unit": payload.unit},
                trigger_mode=payload.trigger_mode,
            )
        except DuplicateRunError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        factories = {
            "naive": lambda: NaiveForecaster(target_unit=payload.unit),
            "seasonal_naive_24h": lambda: SeasonalNaiveForecaster(season_length=24, target_unit=payload.unit),
            "seasonal_naive_168h": lambda: SeasonalNaiveForecaster(season_length=168, target_unit=payload.unit),
            "moving_average_24h": lambda: MovingAverageForecaster(window=24, target_unit=payload.unit),
        }
        if payload.model_id not in factories:
            orch.cancel_run(run_rec.run_id, reason=f"Unsupported synchronous API model: {payload.model_id}")
            raise HTTPException(status_code=400, detail=f"Unsupported API model_id: {payload.model_id!r}.")

        metrics.active_forecast_runs.inc()
        orch.mark_running(run_rec.run_id)
        t_run = time.perf_counter()
        try:
            fb_res = fb_mgr.execute_with_fallback(
                run_id=run_rec.run_id,
                primary_model_id=payload.model_id,
                model_factories=factories,
                history_df=df,
                origin_timestamp=origin_ts,
                horizon=payload.horizon,
                timestamp_column="timestamp",
                target_column="demand",
            )
            if fb_res["fallback_event"] is not None:
                metrics.fallback_events_total.labels(
                    original_model=payload.model_id,
                    status=fb_res["fallback_event"]["status"],
                ).inc()
            if fb_res["status"] == "SAFE_FAILURE":
                run_done = orch.mark_failed(
                    run_rec.run_id,
                    reason=fb_res["fallback_event"]["failure_reason"],
                    duration_seconds=time.perf_counter() - t_run,
                )
                raise HTTPException(
                    status_code=503,
                    detail={"status": "SAFE_FAILURE", "run": run_done.to_dict(), "fallback_event": fb_res["fallback_event"]},
                )

            selected = fb_res["selected_model"]
            fc_df = fb_res["forecast_df"]
            run_done = orch.complete_with_forecast(
                run_id=run_rec.run_id,
                fc_df=fc_df,
                duration_seconds=time.perf_counter() - t_run,
                fallback_used=bool(fb_res["fallback_used"]),
                fallback_model=selected if fb_res["fallback_used"] else None,
            )
            return {
                "run": run_done.to_dict(),
                "fallback_used": fb_res["fallback_used"],
                "selected_model": selected,
                "forecasts": fc_df.assign(
                    forecast_origin=lambda d: d["forecast_origin"].astype(str),
                    target_timestamp=lambda d: d["target_timestamp"].astype(str),
                ).to_dict(orient="records"),
            }
        except HTTPException:
            raise
        except Exception as exc:
            orch.mark_failed(run_rec.run_id, reason=f"{type(exc).__name__}: {exc}", duration_seconds=time.perf_counter() - t_run)
            raise HTTPException(status_code=500, detail="Forecast execution failed safely.") from exc
        finally:
            metrics.active_forecast_runs.dec()

    @app.get("/ops/forecasts/runs")
    def ops_forecast_runs(
        status: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        orch = ForecastOrchestrator(state_dir=_ops_dir(), project_root=root)
        items = orch.list_runs(status=status, limit=limit, offset=offset)
        return {"limit": limit, "offset": offset, "count": len(items), "items": items}

    @app.get("/ops/forecasts/runs/{run_id}")
    def ops_forecast_run_detail(run_id: str) -> dict[str, Any]:
        orch = ForecastOrchestrator(state_dir=_ops_dir(), project_root=root)
        rec = orch.get_run(run_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found.")
        return rec

    @app.post("/ops/models/register")
    def ops_model_register(payload: ModelRegisterRequest) -> dict[str, Any]:
        reg = ModelRegistryStore(_ops_dir() / "model_registry.json")
        try:
            rec = reg.register_model(
                model_id=payload.model_id,
                version=payload.version,
                model_config=payload.model_config_data,
                training_dataset=payload.training_dataset,
                dataset_version=payload.dataset_version,
                trained_at=payload.trained_at,
                validation_metrics=payload.validation_metrics,
            )
            return rec.to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/ops/models/promote")
    def ops_model_promote(payload: ModelPromoteRequest) -> dict[str, Any]:
        reg = ModelRegistryStore(_ops_dir() / "model_registry.json")
        try:
            rec = reg.promote_model(
                model_id=payload.model_id,
                version=payload.version,
                target_status=ModelStatus(payload.target_status),
                approved_by=payload.approved_by,
                validation_evidence=payload.validation_evidence,
                notes=payload.notes,
            )
            return rec.to_dict()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/ops/models")
    def ops_models_list(model_id: str | None = Query(default=None), status: str | None = Query(default=None)) -> dict[str, Any]:
        reg = ModelRegistryStore(_ops_dir() / "model_registry.json")
        items = reg.list_models(model_id=model_id, status=status)
        return {"count": len(items), "items": items}

    @app.get("/ops/drift/events")
    def ops_drift_events(
        severity: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        store = DriftEventStore(_ops_dir() / "drift_events.json")
        items = store.list_events(severity=severity, limit=limit, offset=offset)
        return {"limit": limit, "offset": offset, "count": len(items), "items": items}

    @app.get("/ops/fallbacks/events")
    def ops_fallback_events(
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        mgr = FallbackPolicyManager("validated_hierarchy_v1", [], events_path=_ops_dir() / "fallback_events.json")
        items = mgr.list_events(limit=limit, offset=offset)
        return {"limit": limit, "offset": offset, "count": len(items), "items": items}

    @app.post("/ops/decisions/review")
    def ops_decision_create(payload: DecisionReviewCreateRequest) -> dict[str, Any]:
        store = DecisionReviewStore(_ops_dir() / "decision_reviews.json")
        try:
            fc_df = pd.DataFrame(payload.forecasts)
            rec = store.create_review_item(
                run_id=payload.run_id,
                dataset_id=payload.dataset_id,
                model_id=payload.model_id,
                forecast_df=fc_df,
                peak_risk_level=payload.peak_risk_level,
                calibration_status=payload.calibration_status,
                empirical_picp=payload.empirical_picp,
                nominal_coverage=payload.nominal_coverage,
                extra_warnings=payload.extra_warnings,
            )
            metrics.operator_reviews_total.labels(action="CREATED").inc()
            return rec.to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/ops/decisions/{review_id}/action")
    def ops_decision_action(review_id: str, payload: OperatorActionRequest) -> dict[str, Any]:
        store = DecisionReviewStore(_ops_dir() / "decision_reviews.json")
        try:
            rec = store.record_operator_action(
                review_id=review_id,
                operator_id=payload.operator_id,
                action=OperatorAction(payload.action),
                notes=payload.notes,
            )
            metrics.operator_reviews_total.labels(action=payload.action).inc()
            return rec.to_dict()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/ops/decisions/history")
    def ops_decision_history(
        status: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        store = DecisionReviewStore(_ops_dir() / "decision_reviews.json")
        items = store.list_reviews(status=status, limit=limit, offset=offset)
        return {"limit": limit, "offset": offset, "count": len(items), "items": items}

    # ---- Phase 9 Facility Telemetry Endpoints ----

    @app.post("/telemetry/validate")
    def telemetry_validate(payload: TelemetryValidateRequest) -> dict[str, Any]:
        from energicore.telemetry.schemas import TELEMETRY_SCHEMA_VERSION, TelemetryIngestionReport
        from energicore.telemetry.timestamp_alignment import align_telemetry_timestamps
        from energicore.telemetry.validators import validate_telemetry_dataframe

        t_val = time.perf_counter()
        raw_df = pd.DataFrame(payload.records)
        try:
            accepted, rejected, warnings, errors = validate_telemetry_dataframe(
                raw_df,
                expected_power_unit=payload.expected_power_unit,
                declared_power_unit=payload.declared_power_unit,
                mode=payload.mode,
            )
            if accepted.empty:
                raise ValueError("No valid telemetry records remained after validation.")
            aligned, q_report = align_telemetry_timestamps(
                accepted,
                facility_id=payload.facility_id,
                source_timezone=payload.source_timezone,
                target_frequency=payload.target_frequency,
            )
        except ValueError as exc:
            metrics.record_telemetry_batch(
                source_type="api",
                status="rejected",
                duration_s=time.perf_counter() - t_val,
                rejected=len(raw_df),
            )
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        metrics.telemetry_ingestions_total.labels(
            validation_mode=payload.mode,
            is_synthetic="false",
        ).inc()
        metrics.record_telemetry_batch(
            source_type="api",
            status="accepted",
            duration_s=time.perf_counter() - t_val,
            accepted=len(accepted),
            rejected=len(rejected),
            duplicate=q_report.duplicate_timestamps_resolved,
        )
        ing_report = TelemetryIngestionReport(
            source_identifier="api_telemetry_upload",
            schema_version=TELEMETRY_SCHEMA_VERSION,
            validation_mode=payload.mode,
            record_count=len(raw_df),
            accepted_record_count=len(accepted),
            rejected_record_count=len(rejected),
            missing_interval_count=q_report.n_missing_intervals,
            duplicate_count=q_report.duplicate_timestamps_resolved,
            timestamp_start=str(aligned["timestamp"].min()),
            timestamp_end=str(aligned["timestamp"].max()),
            unit_metadata={"power": payload.expected_power_unit},
            timezone_assumption=f"{payload.source_timezone} -> UTC",
            is_synthetic=False,
            validation_warnings=warnings,
            validation_errors=errors,
        )
        return {
            "ingestion_report": ing_report.to_dict(),
            "quality_report": q_report.to_dict(),
        }

    @app.post("/telemetry/forecast")
    def telemetry_forecast(payload: TelemetryForecastRequest) -> dict[str, Any]:
        from energicore.telemetry.timestamp_alignment import align_telemetry_timestamps
        from energicore.telemetry.validators import validate_telemetry_dataframe

        raw_df = pd.DataFrame(payload.records)
        try:
            accepted, _, _, _ = validate_telemetry_dataframe(
                raw_df,
                expected_power_unit="kW",
                declared_power_unit=payload.declared_power_unit,
                mode="strict",
            )
            aligned, q_report = align_telemetry_timestamps(
                accepted,
                facility_id=payload.facility_id,
                source_timezone=payload.source_timezone,
                target_frequency="1h",
            )
            origin_ts = pd.Timestamp(payload.forecast_origin)
            if origin_ts.tzinfo is not None:
                origin_ts = origin_ts.tz_convert(None)

            forecaster = (
                NaiveForecaster(target_unit="kW")
                if payload.model_id == "naive"
                else SeasonalNaiveForecaster(season_length=24, target_unit="kW")
            )
            orch = ForecastOrchestrator(state_dir=_ops_dir(), project_root=root)
            run_rec = orch.queue_run(
                dataset_id=f"facility_{payload.facility_id}",
                model_id=payload.model_id,
                model_version="1.0.0",
                data_snapshot_id=f"tel_{len(aligned)}",
                forecast_origin=str(origin_ts),
                horizon=payload.horizon,
                config={"horizon": payload.horizon, "unit": "kW", "facility_id": payload.facility_id},
            )
            done_rec, fc_df = orch.execute_run(
                run_rec.run_id,
                forecaster,
                aligned,
                timestamp_column="timestamp",
                target_column="facility_power_kw",
                timeout_seconds=float(runtime_cfg.forecast_timeout_seconds),
                max_retries=int(runtime_cfg.forecast_max_retries),
                worker_pool=app.state.forecast_worker_pool,
            )
            metrics.record_forecast_job(
                model=payload.model_id,
                status=done_rec.status,
                duration_s=float(done_rec.duration_seconds or 0.0),
            )
            if fc_df is None:
                metrics.telemetry_forecasts_total.labels(model=payload.model_id, status="failed").inc()
                raise HTTPException(status_code=400, detail=done_rec.failure_reason or "Facility forecast failed.")
            metrics.telemetry_forecasts_total.labels(model=payload.model_id, status="success").inc()
            return {
                "run": done_rec.to_dict(),
                "quality_report": q_report.to_dict(),
                "forecasts": fc_df.assign(
                    forecast_origin=lambda d: d["forecast_origin"].astype(str),
                    target_timestamp=lambda d: d["target_timestamp"].astype(str),
                ).to_dict(orient="records"),
            }
        except HTTPException:
            raise
        except DuplicateRunError as exc:
            raise HTTPException(status_code=409, detail="Duplicate active forecast run already exists.") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail="Facility forecast execution failed safely.") from exc

    return app


app = create_app()
