"""Tests for Phase 9.8-9.10 /telemetry/* API endpoints, Phase 8 integration, and bounded metrics."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from energicore.api.app import create_app
from energicore.telemetry.adapters.synthetic_adapter import SyntheticTelemetryAdapter


def test_telemetry_api_validate_forecast_and_ops_provenance(tmp_path: Path) -> None:
    syn_df, _, _ = SyntheticTelemetryAdapter().generate(periods=72, frequency="1h", seed=11)
    records = (
        syn_df.assign(timestamp=lambda d: d["timestamp"].astype(str))
        .drop(columns=["is_observed"])
        .to_dict(orient="records")
    )
    origin = str(syn_df["timestamp"].iloc[-1])

    app = create_app(project_root=tmp_path)
    with TestClient(app) as client:
        val_res = client.post(
            "/telemetry/validate",
            json={
                "facility_id": "SYNTHETIC_DC_DEV",
                "declared_power_unit": "kW",
                "expected_power_unit": "kW",
                "source_timezone": "UTC",
                "target_frequency": "1h",
                "mode": "strict",
                "records": records,
            },
        )
        assert val_res.status_code == 200
        assert val_res.json()["ingestion_report"]["accepted_record_count"] == 72
        assert val_res.json()["quality_report"]["completeness_pct"] == 100.0

        # Unit mismatch rejected with 400
        bad_unit = client.post(
            "/telemetry/validate",
            json={
                "facility_id": "SYNTHETIC_DC_DEV",
                "declared_power_unit": "MW",
                "expected_power_unit": "kW",
                "records": records,
            },
        )
        assert bad_unit.status_code == 400

        fc_res = client.post(
            "/telemetry/forecast",
            json={
                "facility_id": "SYNTHETIC_DC_DEV",
                "forecast_origin": origin,
                "horizon": 24,
                "model_id": "seasonal_naive_24h",
                "declared_power_unit": "kW",
                "records": records,
            },
        )
        assert fc_res.status_code == 200
        fc_data = fc_res.json()
        assert fc_data["run"]["status"] == "COMPLETED"
        assert len(fc_data["forecasts"]) == 24

        # Verify Phase 8 /ops/forecasts/runs recorded this facility run
        runs = client.get("/ops/forecasts/runs").json()["items"]
        assert len(runs) == 1
        assert runs[0]["dataset_id"] == "facility_SYNTHETIC_DC_DEV"

        # Bounded Prometheus metrics check
        m_text = client.get("/observability/metrics").text
        assert "energicore_telemetry_ingestions_total" in m_text
        assert "energicore_telemetry_forecasts_total" in m_text

        # Duplicate QUEUED / RUNNING run -> 409 Conflict
        from energicore.operations.orchestration import ForecastOrchestrator

        orch = ForecastOrchestrator(state_dir=tmp_path / "data" / "operations", project_root=tmp_path)
        dup_origin = "2025-02-01 00:00:00"
        q_rec = orch.queue_run(
            dataset_id="facility_SYNTHETIC_DC_DEV",
            model_id="seasonal_naive_24h",
            model_version="1.0.0",
            data_snapshot_id="s1",
            forecast_origin=dup_origin,
            horizon=24,
            config={"horizon": 24, "unit": "kW", "facility_id": "SYNTHETIC_DC_DEV"},
        )
        dup_q = client.post(
            "/telemetry/forecast",
            json={
                "facility_id": "SYNTHETIC_DC_DEV",
                "forecast_origin": dup_origin,
                "horizon": 24,
                "model_id": "seasonal_naive_24h",
                "declared_power_unit": "kW",
                "records": records,
            },
        )
        assert dup_q.status_code == 409

        orch.mark_running(q_rec.run_id)
        dup_r = client.post(
            "/telemetry/forecast",
            json={
                "facility_id": "SYNTHETIC_DC_DEV",
                "forecast_origin": dup_origin,
                "horizon": 24,
                "model_id": "seasonal_naive_24h",
                "declared_power_unit": "kW",
                "records": records,
            },
        )
        assert dup_r.status_code == 409


def test_telemetry_api_record_limit_10000_boundary(tmp_path: Path) -> None:
    import pandas as pd

    app = create_app(project_root=tmp_path)
    ts = pd.date_range("2024-01-01T00:00:00Z", periods=10000, freq="1h")
    records_10k = [
        {"timestamp": str(t), "facility_id": "DC_LIM", "facility_power_kw": 1000.0}
        for t in ts
    ]
    records_10001 = records_10k + [
        {"timestamp": "2025-03-01T00:00:00Z", "facility_id": "DC_LIM", "facility_power_kw": 1000.0}
    ]

    with TestClient(app) as client:
        ok_res = client.post(
            "/telemetry/validate",
            json={
                "facility_id": "DC_LIM",
                "declared_power_unit": "kW",
                "expected_power_unit": "kW",
                "records": records_10k,
            },
        )
        assert ok_res.status_code == 200
        assert ok_res.json()["ingestion_report"]["record_count"] == 10000

        too_many = client.post(
            "/telemetry/validate",
            json={
                "facility_id": "DC_LIM",
                "declared_power_unit": "kW",
                "expected_power_unit": "kW",
                "records": records_10001,
            },
        )
        assert too_many.status_code == 422
