"""Tests for Phase 8 operational API endpoints, bounded metrics, and CI config validity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from fastapi.testclient import TestClient

from energicore.api.app import create_app


def test_ops_api_end_to_end_ingestion_forecast_registry_and_review(tmp_path: Path) -> None:
    app = create_app(project_root=tmp_path)
    ts = pd.date_range("2025-01-01T00:00:00Z", periods=72, freq="1h")
    records = [{"timestamp": str(t), "demand": 42000.0 + float(i)} for i, t in enumerate(ts)]
    origin = str(ts[-1].tz_convert(None))

    with TestClient(app) as client:
        # 1. Ingestion validation (STALE since 2025-01 vs current UTC, or valid schema)
        ing_res = client.post(
            "/ops/ingestion/validate",
            json={
                "dataset_id": "opsd_de_load",
                "series_id": "DE",
                "unit": "MW",
                "expected_unit": "MW",
                "records": records,
            },
        )
        assert ing_res.status_code == 200
        assert ing_res.json()["n_rows"] == 72

        status_res = client.get("/ops/ingestion/status")
        assert status_res.status_code == 200
        assert status_res.json()["total"] == 1

        # 2. Forecast run execution
        fc_res = client.post(
            "/ops/forecasts/run",
            json={
                "dataset_id": "opsd_de_load",
                "model_id": "seasonal_naive_24h",
                "horizon": 24,
                "forecast_origin": origin,
                "unit": "MW",
                "records": records,
            },
        )
        assert fc_res.status_code == 200
        fc_data = fc_res.json()
        assert fc_data["run"]["status"] == "COMPLETED"
        assert len(fc_data["forecasts"]) == 24

        runs_res = client.get("/ops/forecasts/runs")
        assert runs_res.status_code == 200
        assert runs_res.json()["count"] == 1

        # 3. Model registry & controlled promotion
        reg_res = client.post(
            "/ops/models/register",
            json={
                "model_id": "lightgbm_direct",
                "version": "1.0.0",
                "training_dataset": "opsd_de_load",
                "dataset_version": "2020-10-06",
                "trained_at": "2026-12-07T00:00:00Z",
            },
        )
        assert reg_res.status_code == 200
        assert reg_res.json()["status"] == "EXPERIMENTAL"

        # Missing approval -> 400
        bad_prom = client.post(
            "/ops/models/promote",
            json={
                "model_id": "lightgbm_direct",
                "version": "1.0.0",
                "target_status": "ACTIVE",
                "validation_evidence": {"wape_pct": 2.79},
            },
        )
        assert bad_prom.status_code == 400

        good_prom = client.post(
            "/ops/models/promote",
            json={
                "model_id": "lightgbm_direct",
                "version": "1.0.0",
                "target_status": "ACTIVE",
                "approved_by": "ops_lead",
                "validation_evidence": {"wape_pct": 2.79},
            },
        )
        assert good_prom.status_code == 200
        assert good_prom.json()["status"] == "ACTIVE"

        # 4. Human-in-the-loop decision review
        rev_res = client.post(
            "/ops/decisions/review",
            json={
                "run_id": fc_data["run"]["run_id"],
                "dataset_id": "opsd_de_load",
                "model_id": "seasonal_naive_24h",
                "peak_risk_level": "MODERATE",
                "calibration_status": "VALIDATED",
                "empirical_picp": 0.9593,
                "nominal_coverage": 0.90,
                "forecasts": fc_data["forecasts"],
            },
        )
        assert rev_res.status_code == 200
        rev_id = rev_res.json()["review_id"]

        act_res = client.post(
            f"/ops/decisions/{rev_id}/action",
            json={"operator_id": "op_alice", "action": "APPROVED", "notes": "Verified."},
        )
        assert act_res.status_code == 200
        assert act_res.json()["status"] == "APPROVED"
        assert act_res.json()["autonomous_control_issued"] is False

        # 5. Bounded metrics & pagination
        m_res = client.get("/observability/metrics")
        assert m_res.status_code == 200
        assert "energicore_ingestion_events_total" in m_res.text
        assert "energicore_operator_reviews_total" in m_res.text

        # 6. Drift & fallback list endpoints
        assert client.get("/ops/drift/events").status_code == 200
        assert client.get("/ops/fallbacks/events").status_code == 200
        assert client.get("/ops/decisions/history").status_code == 200


def test_ops_api_rejects_invalid_forecast_in_decision_review(tmp_path: Path) -> None:
    app = create_app(project_root=tmp_path)
    with TestClient(app) as client:
        res = client.post(
            "/ops/decisions/review",
            json={
                "run_id": "r1",
                "dataset_id": "ds",
                "model_id": "m",
                "peak_risk_level": "HIGH",
                "forecasts": [{"bad": 1}],
            },
        )
        assert res.status_code == 400


def test_phase8_configs_and_ci_yaml_valid() -> None:
    root = Path(__file__).resolve().parents[1]
    prod_cfg = yaml.safe_load((root / "configs" / "operations_production.yaml").read_text(encoding="utf-8"))
    assert "production_operations" in prod_cfg

    ci_cfg = yaml.safe_load((root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    assert "jobs" in ci_cfg

    dash = json.loads(
        (root / "monitoring" / "grafana" / "dashboards" / "energicore_overview.json").read_text(encoding="utf-8")
    )
    assert len(dash["panels"]) == 8
