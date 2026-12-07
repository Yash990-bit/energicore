"""Phase 10 tests for HTTP telemetry adapter, idempotent ingestion, and forecast job reliability."""

from __future__ import annotations

import concurrent.futures
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
import requests

from energicore.forecasting.base import BaseForecaster
from energicore.operations.orchestration import (
    ForecastOrchestrator,
    InvalidStateTransitionError,
    IsolatedForecastWorkerPool,
    RunStatus,
)
from energicore.telemetry.adapters.base import TelemetryMappingConfig, TelemetrySourceUnavailableError
from energicore.telemetry.adapters.http_adapter import HTTPTelemetryAdapter
from energicore.telemetry.adapters.synthetic_adapter import SyntheticTelemetryAdapter
from energicore.telemetry.ingestion_reliability import TelemetryIngestionStore, compute_records_sha256


class _FakeResponse:
    def __init__(self, status_code: int, payload: object = None, raw_text: str | None = None) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = raw_text if raw_text is not None else json.dumps(payload)
        self.content = self.text.encode("utf-8")

    def json(self) -> object:
        if self._payload is None and self.text == "not-json":
            raise ValueError("Invalid JSON")
        return self._payload


class _FakeSession:
    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def get(self, url: str, params=None, headers=None, timeout=None, allow_redirects=False):  # type: ignore[no-untyped-def]
        self.calls += 1
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _sample_http_records(n: int = 6) -> list[dict[str, object]]:
    base = datetime(2026, 5, 1, 0, 0, tzinfo=timezone.utc)
    return [
        {
            "ts": (base + timedelta(hours=i)).isoformat(),
            "site": "dc-real-01",
            "total_mw": 120.0 + i,
            "it_mw": 90.0 + i,
        }
        for i in range(n)
    ]


def test_http_telemetry_adapter_mapping_retry_and_provenance() -> None:
    mapping = TelemetryMappingConfig(
        source_id="bms_rest_01",
        source_type="http_api",
        is_synthetic=False,
        column_mapping={"ts": "timestamp", "site": "facility_id", "total_mw": "facility_power_kw", "it_mw": "it_power_kw"},
        power_unit_scale=1000.0,
    )
    sess = _FakeSession(
        [
            _FakeResponse(503, {"error": "busy"}),
            _FakeResponse(200, {"records": _sample_http_records(6)}),
        ]
    )
    adapter = HTTPTelemetryAdapter(
        endpoint_url="https://telemetry.example.internal/v1/readings",
        max_retries=2,
        retry_backoff_seconds=0.0,
        auth_token="dummy-token",
        session=sess,  # type: ignore[arg-type]
    )
    aligned, ing_report, q_report = adapter.ingest(
        facility_id="dc-real-01",
        declared_power_unit="kW",
        mapping=mapping,
    )
    assert sess.calls == 2
    assert len(aligned) == 6
    assert ing_report.is_synthetic is False
    assert ing_report.source_identifier == "bms_rest_01"
    assert ing_report.file_checksum_sha256 is not None
    assert float(aligned["facility_power_kw"].iloc[0]) == pytest.approx(120000.0)
    assert q_report.facility_id == "dc-real-01"


def test_http_telemetry_adapter_error_paths() -> None:
    # 401 should NOT retry
    sess_401 = _FakeSession([_FakeResponse(401, {"error": "unauthorized"})])
    adapter_401 = HTTPTelemetryAdapter("https://telemetry.example.internal/v1", max_retries=2, session=sess_401)  # type: ignore[arg-type]
    with pytest.raises(TelemetrySourceUnavailableError, match="401"):
        adapter_401.ingest(facility_id="dc-real-01")
    assert sess_401.calls == 1

    # Timeout exhaustion
    sess_to = _FakeSession([requests.Timeout("timed out"), requests.Timeout("timed out")])
    adapter_to = HTTPTelemetryAdapter("https://telemetry.example.internal/v1", max_retries=1, retry_backoff_seconds=0.0, session=sess_to)  # type: ignore[arg-type]
    with pytest.raises(TelemetrySourceUnavailableError, match="unavailable"):
        adapter_to.ingest(facility_id="dc-real-01")
    assert sess_to.calls == 2

    # Invalid JSON
    sess_bad_json = _FakeSession([_FakeResponse(200, payload=None, raw_text="not-json")])
    adapter_bad_json = HTTPTelemetryAdapter("https://telemetry.example.internal/v1", max_retries=0, session=sess_bad_json)  # type: ignore[arg-type]
    with pytest.raises(TelemetrySourceUnavailableError, match="invalid JSON"):
        adapter_bad_json.ingest(facility_id="dc-real-01")


def test_idempotent_ingestion_store_and_delayed_records(tmp_path: Path) -> None:
    synth = SyntheticTelemetryAdapter()
    df, ing_rep, _ = synth.generate(facility_id="dc-synth-01", periods=24, seed=11)
    df["collection_timestamp"] = (pd.to_datetime(df["timestamp"], utc=True) + pd.Timedelta(hours=5)).astype(str)

    store = TelemetryIngestionStore(tmp_path)
    records_payload = [{"timestamp": str(df["timestamp"].iloc[0]), "facility_power_kw": float(df["facility_power_kw"].iloc[0])}]
    sha = compute_records_sha256(records_payload)
    now_ref = pd.to_datetime(df["timestamp"].max(), utc=True).to_pydatetime() + timedelta(hours=3)

    s1 = store.record_batch("batch_001", sha, ing_rep, df, source_type="synthetic", max_staleness_hours=2.0, reference_now=now_ref)
    assert s1.is_idempotent_replay is False
    assert s1.accepted_records == 24
    assert s1.delayed_records == 24
    assert s1.data_freshness_hours == pytest.approx(3.0)

    s2 = store.record_batch("batch_001", sha, ing_rep, df, source_type="synthetic", max_staleness_hours=2.0, reference_now=now_ref)
    assert s2.is_idempotent_replay is True
    assert s2.skipped_records == s2.total_records
    assert s2.accepted_records == 0


class _FlakyForecaster(BaseForecaster):
    model_name = "flaky"

    def __init__(self, fail_times: int = 1, permanent: bool = False, sleep_s: float = 0.0) -> None:
        super().__init__(target_unit="kW")
        self.fail_times = fail_times
        self.permanent = permanent
        self.sleep_s = sleep_s
        self.calls = 0

    def predict_horizon(self, history_df, origin_timestamp, horizon=24, timestamp_column="timestamp", target_column="demand"):  # type: ignore[override]
        self.calls += 1
        if self.sleep_s > 0:
            time.sleep(self.sleep_s)
        if self.calls <= self.fail_times:
            if self.permanent:
                raise ValueError("Permanent invalid input.")
            raise RuntimeError("Transient backend glitch.")
        return self._build_forecast_frame(pd.Timestamp(origin_timestamp), [100.0] * horizon, horizon)


def _tiny_history() -> pd.DataFrame:
    ts = pd.date_range("2026-05-01", periods=48, freq="1h")
    return pd.DataFrame({"timestamp": ts, "demand": [100.0] * 48})


def test_orchestrator_timeout_retry_cancel_and_cleanup(tmp_path: Path) -> None:
    orch = ForecastOrchestrator(state_dir=tmp_path)
    hist = _tiny_history()
    origin = str(hist["timestamp"].iloc[24])

    # 1. Cancel QUEUED run
    r_cancel = orch.queue_run("ds", "naive", "1.0", "snap", origin, 4)
    cancelled = orch.cancel_run(r_cancel.run_id)
    assert cancelled.status == RunStatus.CANCELLED.value
    with pytest.raises(ValueError, match="Only QUEUED runs"):
        orch.cancel_run(r_cancel.run_id)

    # 2. Bounded retry recovers from transient RuntimeError without duplicate runs
    r_retry = orch.queue_run("ds", "flaky_ok", "1.0", "snap", origin, 4)
    flaky_ok = _FlakyForecaster(fail_times=1)
    done_ok, fc_ok = orch.execute_run(r_retry.run_id, flaky_ok, hist, max_retries=2)
    assert done_ok.status == RunStatus.COMPLETED.value
    assert fc_ok is not None and len(fc_ok) == 4
    assert flaky_ok.calls == 2

    # 3. Permanent ValueError is NOT retried
    r_perm = orch.queue_run("ds", "flaky_perm", "1.0", "snap", origin, 4)
    flaky_perm = _FlakyForecaster(fail_times=5, permanent=True)
    done_perm, fc_perm = orch.execute_run(r_perm.run_id, flaky_perm, hist, max_retries=3)
    assert done_perm.status == RunStatus.FAILED.value
    assert fc_perm is None
    assert flaky_perm.calls == 1

    # 4. Timeout terminates child subprocess and leaves no stray artifact
    r_to = orch.queue_run("ds", "slow", "1.0", "snap", origin, 4)
    slow = _FlakyForecaster(fail_times=0, sleep_s=2.0)
    t_to0 = time.perf_counter()
    done_to, fc_to = orch.execute_run(r_to.run_id, slow, hist, timeout_seconds=0.1, max_retries=0)
    elapsed_to = time.perf_counter() - t_to0
    assert done_to.status == RunStatus.FAILED.value
    assert "ForecastTimeoutError" in (done_to.failure_reason or "")
    assert fc_to is None
    assert elapsed_to < 1.5
    assert not (orch.forecasts_dir / f"{r_to.run_id}.json").exists()

    # 4b. Timed-out retry confirms previous process exited before retrying
    r_to_retry = orch.queue_run("ds", "slow_retry", "1.0", "snap", origin, 4)
    done_to_retry, _ = orch.execute_run(r_to_retry.run_id, slow, hist, timeout_seconds=0.05, max_retries=1)
    assert done_to_retry.status == RunStatus.FAILED.value
    assert "ForecastTimeoutError" in (done_to_retry.failure_reason or "")
    assert "exitcode=-" in (done_to_retry.failure_reason or "") or "terminated" in (done_to_retry.failure_reason or "")

    # 5. Late worker cannot overwrite terminal state or artifacts
    with pytest.raises(InvalidStateTransitionError):
        orch.complete_with_forecast(r_to.run_id, fc_ok, duration_seconds=0.1)
    with pytest.raises(InvalidStateTransitionError):
        orch.mark_failed(r_retry.run_id, reason="late overwrite", duration_seconds=0.1)


def test_http_session_lifecycle_and_ssrf_guards(monkeypatch) -> None:
    # SSRF guards: scheme, localhost, metadata IP, private IP, DNS resolution, redirects
    with pytest.raises(ValueError, match="Unsupported telemetry URL scheme"):
        HTTPTelemetryAdapter("http://telemetry.example.com/v1")
    with pytest.raises(ValueError, match="localhost"):
        HTTPTelemetryAdapter("https://localhost/v1", allow_http=True)
    with pytest.raises(ValueError, match="SSRF policy"):
        HTTPTelemetryAdapter("https://169.254.169.254/latest/meta-data")
    with pytest.raises(ValueError, match="SSRF policy"):
        HTTPTelemetryAdapter("https://10.0.0.5/v1")
    with pytest.raises(ValueError, match="blocked IP"):
        HTTPTelemetryAdapter(
            "https://internal.example.com/v1",
            dns_resolver=lambda _h, _p: ["169.254.169.254"],
        )

    # Explicit private-network opt-in succeeds when configured
    priv_adapter = HTTPTelemetryAdapter(
        "http://10.0.0.5/v1",
        allow_http=True,
        allow_private_network=True,
        session=_FakeSession([_FakeResponse(302, {})]),
    )
    with pytest.raises(TelemetrySourceUnavailableError, match="redirect"):
        priv_adapter.ingest(facility_id="dc-priv-01")

    # Internally created session is closed on both success and exception
    closed_flags: list[bool] = []

    class _TrackedSession(_FakeSession):
        def __init__(self, responses):  # type: ignore[no-untyped-def]
            super().__init__(responses)
            self.closed = False

        def mount(self, prefix: str, adapter: object) -> None:
            pass

        def close(self) -> None:
            self.closed = True
            closed_flags.append(True)

    monkeypatch.setattr(
        "energicore.telemetry.adapters.http_adapter.requests.Session",
        lambda: _TrackedSession([_FakeResponse(200, {"records": _sample_http_records(4)})]),
    )
    mapping_ok = TelemetryMappingConfig(
        source_id="bms_ok",
        column_mapping={"ts": "timestamp", "site": "facility_id", "total_mw": "facility_power_kw", "it_mw": "it_power_kw"},
    )
    adapter_ok = HTTPTelemetryAdapter(
        "https://telemetry.example.com/v1",
        dns_resolver=lambda _h, _p: ["93.184.216.34"],
    )
    aligned, _, _ = adapter_ok.ingest(facility_id="dc-real-01", mapping=mapping_ok)
    assert len(aligned) == 4
    assert closed_flags == [True]

    monkeypatch.setattr(
        "energicore.telemetry.adapters.http_adapter.requests.Session",
        lambda: _TrackedSession([_FakeResponse(500, {"error": "down"})]),
    )
    adapter_err = HTTPTelemetryAdapter(
        "https://telemetry.example.com/v1",
        max_retries=0,
        dns_resolver=lambda _h, _p: ["93.184.216.34"],
    )
    with pytest.raises(TelemetrySourceUnavailableError):
        adapter_err.ingest(facility_id="dc-real-01")
    assert closed_flags == [True, True]


def test_ingestion_store_retention_and_concurrent_updates(tmp_path: Path) -> None:
    synth = SyntheticTelemetryAdapter()
    store = TelemetryIngestionStore(tmp_path, max_retained_batches=3, retention_days=7)
    base_now = datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)

    # Record 5 batches -> bounded to 3 most recent
    for i in range(5):
        df, ing_rep, _ = synth.generate(facility_id=f"dc-{i}", periods=12, seed=i + 1)
        sha = compute_records_sha256([{"batch": i}])
        store.record_batch(
            f"batch_{i}",
            sha,
            ing_rep,
            df,
            reference_now=base_now + timedelta(minutes=i),
        )
    retained = store.list_retained_batches()
    assert [b["batch_id"] for b in retained] == ["batch_2", "batch_3", "batch_4"]

    # Replay of expired batch_0 is treated as fresh (no longer in retained window)
    df0, ing0, _ = synth.generate(facility_id="dc-0", periods=12, seed=1)
    replay_expired = store.record_batch(
        "batch_0",
        compute_records_sha256([{"batch": 0}]),
        ing0,
        df0,
        reference_now=base_now + timedelta(minutes=10),
    )
    assert replay_expired.is_idempotent_replay is False

    # Concurrent batch writes remain intact under lock
    def _write(idx: int) -> None:
        d, ir, _ = synth.generate(facility_id=f"dc-c-{idx}", periods=6, seed=idx + 50)
        store.record_batch(
            f"conc_{idx}",
            compute_records_sha256([{"conc": idx}]),
            ir,
            d,
            reference_now=base_now + timedelta(minutes=20 + idx),
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(_write, range(3)))
    assert len(store.list_retained_batches()) == 3


def test_worker_pool_reuse_timeout_replacement_and_pid_reuse_recovery(tmp_path: Path) -> None:
    orch = ForecastOrchestrator(state_dir=tmp_path)
    hist = _tiny_history()
    origin = str(hist["timestamp"].iloc[24])
    pool = IsolatedForecastWorkerPool(max_workers=1)
    try:
        fast = _FlakyForecaster(fail_times=0)
        r1 = orch.queue_run("ds", "pool_fast", "1.0", "snap1", origin, 4)
        d1, fc1 = orch.execute_run(r1.run_id, fast, hist, timeout_seconds=5.0, worker_pool=pool)
        assert d1.status == RunStatus.COMPLETED.value and fc1 is not None
        pid1 = pool._slots[0].proc.pid

        r2 = orch.queue_run("ds", "pool_fast", "1.0", "snap2", origin, 4)
        d2, fc2 = orch.execute_run(r2.run_id, fast, hist, timeout_seconds=5.0, worker_pool=pool)
        assert d2.status == RunStatus.COMPLETED.value and fc2 is not None
        assert pool._slots[0].proc.pid == pid1  # Warm worker reused

        # Timeout kills the worker and clears the slot
        slow = _FlakyForecaster(fail_times=0, sleep_s=2.0)
        r_to = orch.queue_run("ds", "pool_slow", "1.0", "snap3", origin, 4)
        d_to, fc_to = orch.execute_run(r_to.run_id, slow, hist, timeout_seconds=0.1, worker_pool=pool)
        assert d_to.status == RunStatus.FAILED.value and fc_to is None
        assert pool._slots[0].proc is None

        # Next request respawns a fresh worker with a new PID
        r3 = orch.queue_run("ds", "pool_fast", "1.0", "snap4", origin, 4)
        d3, fc3 = orch.execute_run(r3.run_id, fast, hist, timeout_seconds=5.0, worker_pool=pool)
        assert d3.status == RunStatus.COMPLETED.value and fc3 is not None
        assert pool._slots[0].proc.pid != pid1
    finally:
        pool.shutdown()

    # Expired lease recovers even if worker_pid matches a live PID (guards against PID reuse)
    r_lease = orch.queue_run("ds", "naive", "1.0", "snap5", origin, 4)
    orch.mark_running(r_lease.run_id, lease_seconds=0.0, worker_pid=os.getpid())
    time.sleep(0.02)
    assert orch.recover_stale_running_runs(timeout_seconds=300.0) == 1
    assert orch.get_run(r_lease.run_id)["status"] == RunStatus.FAILED.value


def test_http_adapter_pins_validated_ip_and_blocks_ipv6_link_local(monkeypatch) -> None:
    with pytest.raises(ValueError, match="blocked IP"):
        HTTPTelemetryAdapter(
            "https://telemetry.example.com/v1",
            dns_resolver=lambda _h, _p: ["fe80::1"],
        )

    captured: dict[str, object] = {}

    class _PinCaptureSession(_FakeSession):
        def __init__(self) -> None:
            super().__init__([_FakeResponse(200, {"records": _sample_http_records(4)})])
            self.mounted: list[str] = []

        def mount(self, prefix: str, adapter: object) -> None:
            self.mounted.append(prefix)

        def get(self, url: str, params=None, headers=None, timeout=None, allow_redirects=False):  # type: ignore[no-untyped-def]
            captured["url"] = url
            captured["headers"] = dict(headers or {})
            return super().get(url, params=params, headers=headers, timeout=timeout, allow_redirects=allow_redirects)

        def close(self) -> None:
            captured["closed"] = True

    sess = _PinCaptureSession()
    monkeypatch.setattr("energicore.telemetry.adapters.http_adapter.requests.Session", lambda: sess)
    mapping_ok = TelemetryMappingConfig(
        source_id="bms_pin",
        column_mapping={"ts": "timestamp", "site": "facility_id", "total_mw": "facility_power_kw", "it_mw": "it_power_kw"},
    )
    adapter = HTTPTelemetryAdapter(
        "https://telemetry.example.com:8443/v1",
        dns_resolver=lambda _h, _p: ["93.184.216.34"],
    )
    aligned, _, _ = adapter.ingest(facility_id="dc-real-01", mapping=mapping_ok)
    assert len(aligned) == 4
    assert captured["url"] == "https://93.184.216.34:8443/v1"
    assert captured["headers"]["Host"] == "telemetry.example.com:8443"
    assert "https://" in sess.mounted
    assert captured["closed"] is True
