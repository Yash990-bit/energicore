"""Tests for Prometheus metrics, health probes, and observability/monitoring endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from energicore.api.app import create_app
from energicore.observability.health import (
    check_detailed_health,
    check_liveness,
    check_readiness,
)
from energicore.observability.metrics import ObservabilityMetrics


def test_observability_metrics_records_and_renders_prometheus() -> None:
    metrics = ObservabilityMetrics()
    metrics.record_http_request(method="GET", route="/health/live", status_code=200, duration_s=0.012)
    metrics.record_forecast_execution(
        model="lightgbm_direct",
        duration_s=0.145,
        success=True,
        fallback_used=False,
        mean_interval_width=41250.0,
    )

    rendered = metrics.render_prometheus().decode("utf-8")
    assert "energicore_http_requests_total" in rendered
    assert "energicore_forecast_requests_total" in rendered
    assert "lightgbm_direct" in rendered

    snapshot = metrics.summary_snapshot()
    assert isinstance(snapshot, dict)


def test_health_probes_return_expected_structure(tmp_path: Path) -> None:
    live = check_liveness()
    assert live["status"] == "alive"

    ready_missing, payload_missing = check_readiness(tmp_path)
    assert ready_missing is False
    assert payload_missing["status"] in {"not_ready", "degraded", "unhealthy"}

    repo_root = Path(__file__).resolve().parents[1]
    ready_ok, payload_ok = check_readiness(repo_root)
    assert ready_ok is True
    assert payload_ok["status"] == "ready"

    detailed = check_detailed_health(repo_root)
    assert detailed["status"] == "healthy"
    assert "liveness" in detailed
    assert "checks" in detailed["readiness"]


def test_api_observability_and_monitoring_endpoints() -> None:
    app = create_app()
    with TestClient(app) as client:
        live_res = client.get("/health/live")
        assert live_res.status_code == 200
        assert live_res.json()["status"] == "alive"

        ready_res = client.get("/health/ready")
        assert ready_res.status_code == 200
        assert ready_res.json()["status"] == "ready"

        detailed_res = client.get("/health/detailed")
        assert detailed_res.status_code == 200
        assert "readiness" in detailed_res.json()

        metrics_res = client.get("/observability/metrics")
        assert metrics_res.status_code == 200
        assert "energicore_http_requests_total" in metrics_res.text

        status_res = client.get("/observability/status")
        assert status_res.status_code == 200
        status_json = status_res.json()
        assert status_json["observability_enabled"] is True
        assert status_json["tracing_enabled"] is True
        assert status_json["metrics_enabled"] is True

        models_res = client.get("/monitoring/models")
        assert models_res.status_code == 200
        assert "models" in models_res.json()

        drift_res = client.get("/monitoring/drift")
        assert drift_res.status_code == 200
        assert "test_vs_train" in drift_res.json()

        rel_res = client.get("/monitoring/forecast-reliability")
        assert rel_res.status_code == 200
        assert "models" in rel_res.json()


def test_api_readiness_returns_503_when_artifacts_missing(tmp_path: Path) -> None:
    app = create_app(project_root=tmp_path)
    with TestClient(app) as client:
        ready_res = client.get("/health/ready")
        assert ready_res.status_code == 503

        models_res = client.get("/monitoring/models")
        assert models_res.status_code == 404

        drift_res = client.get("/monitoring/drift")
        assert drift_res.status_code == 404

        rel_res = client.get("/monitoring/forecast-reliability")
        assert rel_res.status_code == 404
