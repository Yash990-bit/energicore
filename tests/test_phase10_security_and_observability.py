"""Phase 10 tests for API security hardening, startup recovery, and observability metrics."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from energicore.api.app import create_app
from energicore.api.security import RequestHardeningMiddleware
from energicore.config.runtime import load_runtime_config
from energicore.observability.metrics import ObservabilityMetrics
from energicore.operations.orchestration import ForecastOrchestrator, RunStatus


def test_api_security_auth_payload_limit_rate_limit_and_request_id(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ENERGICORE_ENV", "production")
    monkeypatch.setenv("ENERGICORE_API_KEY", "unit-test-secret-key")
    monkeypatch.setenv("ENERGICORE_CORS_ORIGINS", "https://dashboard.example.com")
    monkeypatch.setenv("ENERGICORE_MAX_REQUEST_BYTES", "2048")
    monkeypatch.setenv("ENERGICORE_RATE_LIMIT_RPM", "3")
    monkeypatch.setenv("ENERGICORE_STATE_DIR", str(tmp_path / "ops"))

    app = create_app()
    client = TestClient(app)

    # Probes remain accessible without API key and propagate X-Request-ID
    r_live = client.get("/health/live", headers={"X-Request-ID": "req-probe-1"})
    assert r_live.status_code == 200
    assert r_live.headers["X-Request-ID"] == "req-probe-1"

    # CORS preflight OPTIONS works without API key and returns CORS headers
    r_preflight = client.options(
        "/telemetry/validate",
        headers={
            "Origin": "https://dashboard.example.com",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "X-API-Key,Content-Type",
        },
    )
    assert r_preflight.status_code == 200
    assert r_preflight.headers.get("access-control-allow-origin") == "https://dashboard.example.com"

    # Protected route rejects missing/wrong API key AND includes CORS headers for allowed origin
    r_unauth = client.post(
        "/telemetry/validate",
        json={"facility_id": "dc1", "records": []},
        headers={"Origin": "https://dashboard.example.com"},
    )
    assert r_unauth.status_code == 401
    assert r_unauth.headers.get("access-control-allow-origin") == "https://dashboard.example.com"

    # Oversized payload rejected with 413
    headers = {"X-API-Key": "unit-test-secret-key"}
    big_payload = {"facility_id": "dc1", "records": [{"x": "a" * 3000}]}
    r_big = client.post("/telemetry/validate", json=big_payload, headers=headers)
    assert r_big.status_code == 413

    # Valid auth succeeds and hits rate limit after 3 requests
    r_ok1 = client.get("/health/detailed", headers=headers)
    assert r_ok1.status_code == 200
    assert r_ok1.json()["runtime_config"]["api_key_configured"] is True
    assert "unit-test-secret-key" not in r_ok1.text

    r_ok2 = client.get("/health/detailed", headers=headers)
    r_ok3 = client.get("/health/detailed", headers=headers)
    assert r_ok2.status_code == 200 and r_ok3.status_code == 200

    r_rl = client.get("/health/detailed", headers=headers)
    assert r_rl.status_code == 429


def test_lifespan_startup_recovers_stale_running_runs(monkeypatch, tmp_path: Path) -> None:
    ops_dir = tmp_path / "ops"
    orch = ForecastOrchestrator(state_dir=ops_dir)
    rec = orch.queue_run("ds", "naive", "1.0", "snap", "2026-05-01T00:00:00", 24)
    orch.mark_running(rec.run_id)
    # Force started_at to 1 hour ago
    runs = orch._load_runs()
    runs[0]["started_at"] = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    orch._save_runs(runs)

    monkeypatch.setenv("ENERGICORE_ENV", "testing")
    monkeypatch.setenv("ENERGICORE_STATE_DIR", str(ops_dir))
    monkeypatch.setenv("ENERGICORE_STALE_RUN_TIMEOUT_SECONDS", "60")

    with TestClient(create_app()) as _client:
        updated = orch.get_run(rec.run_id)
        assert updated is not None
        assert updated["status"] == RunStatus.FAILED.value


def test_phase10_observability_metrics_registration_and_safety() -> None:
    m = ObservabilityMetrics()
    m.record_telemetry_batch(
        source_type="http_api",
        status="accepted",
        duration_s=0.12,
        accepted=10,
        rejected=1,
        duplicate=2,
        delayed=1,
        freshness_hours=0.5,
    )
    m.record_forecast_job(model="naive", status="COMPLETED", duration_s=0.05)

    text = m.render_prometheus().decode("utf-8")
    assert "energicore_telemetry_batches_total" in text
    assert "energicore_telemetry_records_total" in text
    assert "energicore_telemetry_data_freshness_hours" in text
    assert "energicore_forecast_jobs_total" in text
    assert "energicore_forecast_job_duration_seconds" in text

    # Observability failures must not crash callers
    m.telemetry_batches_total = None  # type: ignore[assignment]
    m.record_telemetry_batch(source_type="http_api", status="accepted", duration_s=0.1)


def test_chunked_body_limit_and_rate_limiter_eviction() -> None:
    cfg = load_runtime_config(
        env={
            "ENERGICORE_ENV": "testing",
            "ENERGICORE_MAX_REQUEST_BYTES": "1024",
            "ENERGICORE_RATE_LIMIT_RPM": "2",
        }
    )

    async def _dummy_app(scope, receive, send):  # type: ignore[no-untyped-def]
        while True:
            msg = await receive()
            if not msg.get("more_body", False):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    mw = RequestHardeningMiddleware(_dummy_app, config=cfg, max_tracked_clients=64)

    # 1. Chunked body without Content-Length exceeding 1024 bytes returns 413
    chunks = [
        {"type": "http.request", "body": b"x" * 700, "more_body": True},
        {"type": "http.request", "body": b"y" * 700, "more_body": False},
    ]
    sent: list[dict[str, object]] = []

    async def _receive():  # type: ignore[no-untyped-def]
        return chunks.pop(0) if chunks else {"type": "http.request", "body": b"", "more_body": False}

    async def _send(msg):  # type: ignore[no-untyped-def]
        sent.append(msg)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/telemetry/validate",
        "headers": [],
        "client": ("10.1.1.1", 12345),
    }
    asyncio.run(mw(scope, _receive, _send))
    assert sent[0]["status"] == 413

    # 2. Rate limiter evicts idle/excess client entries to stay bounded
    for i in range(100):
        mw._is_rate_limited(f"198.51.100.{i}", now=100.0 + i * 0.01)
    assert len(mw._requests_by_client) <= 64

    # 3. Untrusted X-Forwarded-For is ignored when trusted_proxies is empty
    ip = mw._extract_client_ip(
        {"client": ("192.0.2.10", 5000)},
        {b"x-forwarded-for": b"1.2.3.4"},
    )
    assert ip == "192.0.2.10"
