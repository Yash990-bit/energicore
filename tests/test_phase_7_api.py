"""Tests for Phase 7 read-only /validation/* API endpoints and bounded metrics."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from energicore.api.app import create_app


def test_validation_endpoints_return_404_when_missing(tmp_path: Path) -> None:
    app = create_app(project_root=tmp_path)
    with TestClient(app) as client:
        for route in [
            "/validation/status",
            "/validation/datasets",
            "/validation/summary",
            "/validation/robustness",
            "/validation/reliability",
            "/validation/peak-performance",
        ]:
            res = client.get(route)
            assert res.status_code == 404


def test_validation_endpoints_serve_reports_and_metrics(tmp_path: Path) -> None:
    p7 = tmp_path / "reports" / "phase_7"
    p7.mkdir(parents=True)
    filenames = {
        "/validation/status": "phase_7_acceptance_audit.json",
        "/validation/datasets": "external_dataset_summary.json",
        "/validation/summary": "cross_dataset_benchmark.json",
        "/validation/robustness": "robustness_evaluation.json",
        "/validation/reliability": "external_uncertainty_evaluation.json",
        "/validation/peak-performance": "peak_evaluation.json",
    }
    for route, fname in filenames.items():
        (p7 / fname).write_text(json.dumps({"route": route, "ok": True}), encoding="utf-8")

    app = create_app(project_root=tmp_path)
    app.state.metrics.external_validation_runs_total.labels(
        dataset="opsd_de_load",
        model="lightgbm_direct",
        status="success",
    ).inc()

    with TestClient(app) as client:
        for route in filenames:
            res = client.get(route)
            assert res.status_code == 200
            assert res.json()["ok"] is True

        m_res = client.get("/observability/metrics")
        assert m_res.status_code == 200
        assert "energicore_external_validation_runs_total" in m_res.text
