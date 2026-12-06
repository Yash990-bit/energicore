"""Tests for Phase 8 atomic JSON persistence, concurrency locks, timeout recovery, and dedup."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from energicore.api.app import create_app
from energicore.operations.drift_monitor import evaluate_delayed_actuals
from energicore.operations.model_registry import ModelRegistryStore
from energicore.operations.orchestration import DuplicateRunError, ForecastOrchestrator, RunStatus
from energicore.operations.state_store import CorruptedStateError, atomic_write_json, read_json_list


def _mp_worker_queue(args: tuple[str, int]) -> str:
    state_dir_str, idx = args
    orch = ForecastOrchestrator(state_dir=Path(state_dir_str))
    try:
        rec = orch.queue_run(
            dataset_id="opsd_de_load",
            model_id="seasonal_naive_24h",
            model_version="1.0.0",
            data_snapshot_id=f"mp_snap_{idx}",
            forecast_origin="2025-01-03T23:00:00",
            horizon=24,
            config={"horizon": 24},
        )
        return f"OK:{rec.run_id}"
    except DuplicateRunError:
        return "DUP"


def test_corrupted_json_state_raises_controlled_error(tmp_path: Path) -> None:
    runs_file = tmp_path / "forecast_runs.json"
    runs_file.write_text("{corrupted json!!!", encoding="utf-8")
    orch = ForecastOrchestrator(state_dir=tmp_path)
    with pytest.raises(CorruptedStateError):
        orch.list_runs()


def test_concurrent_duplicate_run_protection_and_registry_atomicity(tmp_path: Path) -> None:
    orch = ForecastOrchestrator(state_dir=tmp_path)

    def _try_queue(_i: int) -> str:
        try:
            rec = orch.queue_run(
                dataset_id="opsd_de_load",
                model_id="seasonal_naive_24h",
                model_version="1.0.0",
                data_snapshot_id="snap_conc",
                forecast_origin="2025-01-03T23:00:00",
                horizon=24,
                config={"horizon": 24},
            )
            return f"OK:{rec.run_id}"
        except DuplicateRunError:
            return "DUP"

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_try_queue, range(8)))

    assert sum(r.startswith("OK:") for r in results) == 1
    assert sum(r == "DUP" for r in results) == 7
    assert len(orch.list_runs()) == 1

    reg = ModelRegistryStore(tmp_path / "model_registry.json")

    def _reg_version(i: int) -> str:
        rec = reg.register_model(
            model_id="lightgbm_direct",
            version=f"1.0.{i}",
            model_config={"horizon": 24},
            training_dataset="opsd_de_load",
            dataset_version="2020-10-06",
            trained_at="2026-12-07T00:00:00Z",
        )
        return rec.version

    with ThreadPoolExecutor(max_workers=6) as pool:
        vers = list(pool.map(_reg_version, range(6)))
    assert len(vers) == 6
    assert len(reg.list_models()) == 6


def test_recover_stale_running_runs_marks_timeout_as_failed(tmp_path: Path) -> None:
    orch = ForecastOrchestrator(state_dir=tmp_path)
    rec = orch.queue_run(
        dataset_id="opsd_de_load",
        model_id="seasonal_naive_24h",
        model_version="1.0.0",
        data_snapshot_id="snap_to",
        forecast_origin="2025-01-03T23:00:00",
        horizon=24,
    )
    running = orch.mark_running(rec.run_id)
    # Backdate started_at by 600s
    runs = orch._load_runs()
    runs[0]["started_at"] = (datetime.now(timezone.utc) - timedelta(seconds=600)).isoformat()
    orch._save_runs(runs)

    recovered = orch.recover_stale_running_runs(timeout_seconds=300.0)
    assert recovered == 1
    after = orch.get_run(running.run_id)
    assert after is not None
    assert after["status"] == RunStatus.FAILED.value
    assert "timeout" in after["failure_reason"].lower()


def test_api_fallback_persisted_and_safe_failure_marks_run_failed(tmp_path: Path) -> None:
    app = create_app(project_root=tmp_path)
    ts = pd.date_range("2025-01-01T00:00:00Z", periods=3, freq="1h")
    records_ok = [{"timestamp": str(t), "demand": 42000.0} for t in ts]
    records_nan = [{"timestamp": str(t), "demand": float("nan")} for t in ts]

    with TestClient(app) as client:
        # 1. seasonal_naive_24h fails (<24h) -> falls back to moving_average_24h and persists fallback_used
        fb_res = client.post(
            "/ops/forecasts/run",
            json={
                "dataset_id": "opsd_de_load",
                "model_id": "seasonal_naive_24h",
                "horizon": 24,
                "forecast_origin": str(ts[-1]),
                "unit": "MW",
                "records": records_ok,
            },
        )
        assert fb_res.status_code == 200
        assert fb_res.json()["fallback_used"] is True
        assert fb_res.json()["run"]["fallback_used"] is True
        assert fb_res.json()["run"]["fallback_model"] == "naive"

        # 2. All models fail (missing origin) -> 503 SAFE_FAILURE and run marked FAILED
        res = client.post(
            "/ops/forecasts/run",
            json={
                "dataset_id": "opsd_de_load",
                "model_id": "seasonal_naive_24h",
                "horizon": 24,
                "forecast_origin": "2025-02-01T00:00:00Z",
                "unit": "MW",
                "records": records_ok,
            },
        )
        assert res.status_code == 503
        runs = client.get("/ops/forecasts/runs").json()["items"]
        assert runs[0]["status"] == RunStatus.FAILED.value


def test_evaluate_delayed_actuals_deduplicates_repeated_observations() -> None:
    fc_ts = pd.date_range("2025-01-01T01:00:00", periods=2, freq="1h")
    fc_df = pd.DataFrame(
        {
            "forecast_origin": [pd.Timestamp("2025-01-01T00:00:00")] * 2,
            "target_timestamp": fc_ts,
            "horizon": [1, 2],
            "predicted_demand": [100.0, 200.0],
        }
    )
    # Repeated duplicate actuals for the same timestamp must NOT inflate n_matched
    act_df = pd.DataFrame(
        {
            "timestamp": [fc_ts[0], fc_ts[0], fc_ts[0], fc_ts[1]],
            "demand": [100.0, 100.0, 110.0, 220.0],
        }
    )
    q = evaluate_delayed_actuals(fc_df, act_df, as_of=fc_ts[1])
    assert q["n_matched"] == 2
    assert q["mae"] == pytest.approx(15.0)


def test_cross_process_flock_prevents_lost_updates_and_duplicates(tmp_path: Path) -> None:
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as pool:
        results = list(pool.map(_mp_worker_queue, [(str(tmp_path), i) for i in range(4)]))

    assert sum(r.startswith("OK:") for r in results) == 1
    assert sum(r == "DUP" for r in results) == 3
    orch = ForecastOrchestrator(state_dir=tmp_path)
    assert len(orch.list_runs()) == 1


def test_crash_before_os_replace_preserves_prior_committed_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "state.json"
    atomic_write_json(target, [{"id": 1}])

    def _simulate_crash(*_args, **_kwargs) -> None:
        raise OSError("Simulated power loss before os.replace")

    monkeypatch.setattr("energicore.operations.state_store.os.replace", _simulate_crash)
    with pytest.raises(OSError, match="Simulated power loss"):
        atomic_write_json(target, [{"id": 1}, {"id": 2}])

    # Prior committed state remains intact and valid, with no orphan temp file left behind
    assert read_json_list(target) == [{"id": 1}]
    leftover_tmps = [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert leftover_tmps == []
