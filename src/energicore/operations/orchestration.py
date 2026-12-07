"""Phase 8.2 Reproducible forecast execution orchestration and run lifecycle."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import pickle
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import pandas as pd

from energicore.evaluation.experiment_manifest import get_git_commit
from energicore.forecasting.base import BaseForecaster, validate_forecast_df
from energicore.operations.state_store import (
    atomic_write_json,
    locked_state_file,
    read_json_list,
)


class RunStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class DuplicateRunError(RuntimeError):
    """Raised when an active QUEUED/RUNNING execution already exists for the same run identity."""


class ForecastTimeoutError(TimeoutError):
    """Raised when a forecast execution exceeds its configured timeout."""


class InvalidStateTransitionError(RuntimeError):
    """Raised when a state transition is rejected because the run is no longer in the expected state."""


def _is_pid_alive(pid: int) -> bool:
    """Check whether a local OS process is currently alive."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _subprocess_predict_worker(
    conn: Any,
    forecaster: BaseForecaster,
    history_df: pd.DataFrame,
    origin_iso: str,
    horizon: int,
    timestamp_column: str,
    target_column: str,
) -> None:
    """Execute forecaster.predict_horizon inside an isolated child process without touching state files."""
    try:
        fc_df = forecaster.predict_horizon(
            history_df=history_df,
            origin_timestamp=pd.Timestamp(origin_iso),
            horizon=horizon,
            timestamp_column=timestamp_column,
            target_column=target_column,
        )
        conn.send(("ok", fc_df))
    except BaseException as exc:
        conn.send(("err", type(exc).__name__, str(exc)))
    finally:
        conn.close()


def _pool_worker_loop(conn: Any) -> None:
    """Long-lived isolated worker loop; exits cleanly on sentinel or parent Pipe EOF."""
    try:
        while True:
            try:
                task = conn.recv()
            except (EOFError, OSError):
                break
            if task is None:
                break
            forecaster, history_df, origin_iso, horizon, timestamp_column, target_column = task
            try:
                fc_df = forecaster.predict_horizon(
                    history_df=history_df,
                    origin_timestamp=pd.Timestamp(origin_iso),
                    horizon=horizon,
                    timestamp_column=timestamp_column,
                    target_column=target_column,
                )
                conn.send(("ok", fc_df))
            except BaseException as exc:
                conn.send(("err", type(exc).__name__, str(exc)))
    finally:
        try:
            conn.close()
        except Exception:
            pass


class _WorkerSlot:
    """Single-occupancy isolated worker slot with deterministic termination on timeout."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.proc: Any | None = None
        self.conn: Any | None = None

    def _ensure_started(self) -> None:
        if self.proc is not None and self.proc.is_alive() and self.conn is not None:
            return
        self.close(force=True)
        ctx = multiprocessing.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe(duplex=True)
        proc = ctx.Process(target=_pool_worker_loop, args=(child_conn,), daemon=True)
        proc.start()
        child_conn.close()
        self.proc = proc
        self.conn = parent_conn

    def close(self, force: bool = False) -> None:
        conn, proc = self.conn, self.proc
        self.conn = None
        self.proc = None
        if conn is not None:
            if not force:
                try:
                    conn.send(None)
                except Exception:
                    pass
            try:
                conn.close()
            except Exception:
                pass
        if proc is not None:
            if force and proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=2.0)
            else:
                proc.join(timeout=1.5)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=2.0)
                    if proc.is_alive():
                        proc.kill()
                        proc.join(timeout=2.0)


class IsolatedForecastWorkerPool:
    """Warm bounded pool of isolated spawn worker processes with hard kill on timeout."""

    def __init__(self, max_workers: int = 2) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1.")
        self.max_workers = int(max_workers)
        self._slots = [_WorkerSlot() for _ in range(self.max_workers)]
        self._rr_lock = threading.Lock()
        self._rr_idx = 0
        self._closed = False

    def _next_slot(self) -> _WorkerSlot:
        # Prefer an unlocked slot first; otherwise round-robin
        for slot in self._slots:
            if not slot.lock.locked():
                return slot
        with self._rr_lock:
            slot = self._slots[self._rr_idx % self.max_workers]
            self._rr_idx += 1
            return slot

    def execute(
        self,
        forecaster: BaseForecaster,
        history_df: pd.DataFrame,
        origin_iso: str,
        horizon: int,
        timestamp_column: str,
        target_column: str,
        timeout_seconds: float,
    ) -> pd.DataFrame:
        if self._closed:
            raise RuntimeError("IsolatedForecastWorkerPool has been shut down.")
        try:
            pickle.dumps(forecaster)
        except Exception as exc:
            raise ValueError(
                "Timed execution requires a picklable forecaster for isolated subprocess execution."
            ) from exc

        slot = self._next_slot()
        with slot.lock:
            slot._ensure_started()
            assert slot.conn is not None and slot.proc is not None
            try:
                slot.conn.send((forecaster, history_df, origin_iso, horizon, timestamp_column, target_column))
                if slot.conn.poll(timeout_seconds):
                    msg = slot.conn.recv()
                else:
                    pid = slot.proc.pid
                    slot.close(force=True)
                    raise ForecastTimeoutError(
                        f"Forecast pool worker (pid={pid}) timed out after {timeout_seconds}s and was terminated."
                    )
            except ForecastTimeoutError:
                raise
            except (EOFError, BrokenPipeError, OSError) as exc:
                slot.close(force=True)
                raise RuntimeError(f"Forecast pool worker crashed unexpectedly: {exc}") from exc

        if msg[0] == "ok":
            return msg[1]
        exc_name, exc_detail = msg[1], msg[2]
        if exc_name in {"ValueError", "TypeError", "KeyError"}:
            raise ValueError(f"{exc_name}: {exc_detail}")
        raise RuntimeError(f"{exc_name}: {exc_detail}")

    def shutdown(self) -> None:
        self._closed = True
        for slot in self._slots:
            with slot.lock:
                slot.close(force=False)


@dataclass
class ForecastRunRecord:
    run_id: str
    run_key: str
    dataset_id: str
    model_id: str
    model_version: str
    data_snapshot_id: str
    forecast_origin: str
    horizon: int
    status: str
    trigger_mode: str
    queued_at: str
    started_at: str | None
    completed_at: str | None
    duration_seconds: float | None
    config_hash: str
    git_commit: str
    output_artifact_path: str | None = None
    fallback_used: bool = False
    fallback_model: str | None = None
    failure_reason: str | None = None
    worker_pid: int | None = None
    lease_expires_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_config_hash(config: dict[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


class ForecastOrchestrator:
    """File-backed forecast execution orchestrator with run lifecycle & provenance."""

    def __init__(self, state_dir: Path, project_root: Path | None = None) -> None:
        self.state_dir = state_dir
        self.runs_path = state_dir / "forecast_runs.json"
        self.forecasts_dir = state_dir / "forecasts"
        self.project_root = project_root or Path(__file__).resolve().parents[3]

    def _load_runs(self) -> list[dict[str, Any]]:
        return read_json_list(self.runs_path)

    def _save_runs(self, runs: list[dict[str, Any]]) -> None:
        atomic_write_json(self.runs_path, runs)

    def recover_stale_running_runs(self, timeout_seconds: float = 300.0) -> int:
        """Mark abandoned RUNNING runs as FAILED (lease expiry overrides PID checks to guard against PID reuse)."""
        now = datetime.now(timezone.utc)
        recovered = 0
        with locked_state_file(self.runs_path):
            runs = self._load_runs()
            for r in runs:
                if r["status"] != RunStatus.RUNNING.value:
                    continue
                lease_raw = r.get("lease_expires_at")
                started_raw = r.get("started_at")
                started = datetime.fromisoformat(started_raw) if started_raw else now
                elapsed = (now - started).total_seconds()

                if lease_raw:
                    lease_dt = datetime.fromisoformat(lease_raw)
                    if now < lease_dt:
                        continue
                    # Expired lease: recover unconditionally (safe against OS PID reuse)
                else:
                    pid = r.get("worker_pid")
                    if elapsed < timeout_seconds and isinstance(pid, int) and pid != os.getpid() and _is_pid_alive(pid):
                        continue
                    if elapsed < timeout_seconds:
                        continue

                r["status"] = RunStatus.FAILED.value
                r["completed_at"] = now.isoformat()
                r["duration_seconds"] = round(elapsed, 4)
                r["failure_reason"] = f"Run exceeded timeout ({timeout_seconds}s) and was recovered as FAILED."
                recovered += 1
            if recovered > 0:
                self._save_runs(runs)
        return recovered

    def queue_run(
        self,
        dataset_id: str,
        model_id: str,
        model_version: str,
        data_snapshot_id: str,
        forecast_origin: str,
        horizon: int,
        config: dict[str, Any] | None = None,
        trigger_mode: str = "manual",
    ) -> ForecastRunRecord:
        """Queue a forecast run while preventing duplicate active QUEUED/RUNNING runs."""
        cfg_hash = compute_config_hash(config or {})
        run_key = f"{dataset_id}:{model_id}:{forecast_origin}:{horizon}:{cfg_hash}"
        with locked_state_file(self.runs_path):
            runs = self._load_runs()
            for r in runs:
                if r["run_key"] == run_key and r["status"] in {RunStatus.QUEUED.value, RunStatus.RUNNING.value}:
                    raise DuplicateRunError(f"Active run already exists for run_key={run_key!r} (run_id={r['run_id']}).")

            rec = ForecastRunRecord(
                run_id=f"run_{uuid.uuid4().hex[:12]}",
                run_key=run_key,
                dataset_id=dataset_id,
                model_id=model_id,
                model_version=model_version,
                data_snapshot_id=data_snapshot_id,
                forecast_origin=str(forecast_origin),
                horizon=horizon,
                status=RunStatus.QUEUED.value,
                trigger_mode=trigger_mode,
                queued_at=datetime.now(timezone.utc).isoformat(),
                started_at=None,
                completed_at=None,
                duration_seconds=None,
                config_hash=cfg_hash,
                git_commit=get_git_commit(self.project_root),
            )
            runs.append(rec.to_dict())
            self._save_runs(runs)
            return rec

    def _update_run(self, rec: ForecastRunRecord) -> None:
        with locked_state_file(self.runs_path):
            runs = self._load_runs()
            for i, r in enumerate(runs):
                if r["run_id"] == rec.run_id:
                    runs[i] = rec.to_dict()
                    self._save_runs(runs)
                    return
            raise KeyError(f"Run {rec.run_id!r} not found.")

    def cancel_run(self, run_id: str, reason: str = "Cancelled by operator") -> ForecastRunRecord:
        with locked_state_file(self.runs_path):
            runs = self._load_runs()
            for r in runs:
                if r["run_id"] == run_id:
                    if r["status"] != RunStatus.QUEUED.value:
                        raise ValueError(f"Only QUEUED runs can be cancelled; got {r['status']}.")
                    r["status"] = RunStatus.CANCELLED.value
                    r["completed_at"] = datetime.now(timezone.utc).isoformat()
                    r["failure_reason"] = reason
                    self._save_runs(runs)
                    return ForecastRunRecord(**r)
            raise KeyError(f"Run {run_id!r} not found.")

    def mark_running(
        self,
        run_id: str,
        lease_seconds: float | None = None,
        worker_pid: int | None = None,
    ) -> ForecastRunRecord:
        with locked_state_file(self.runs_path):
            runs = self._load_runs()
            for i, r in enumerate(runs):
                if r["run_id"] == run_id:
                    if r["status"] != RunStatus.QUEUED.value:
                        raise ValueError(f"Run {run_id!r} must be QUEUED to start; got {r['status']}.")
                    now = datetime.now(timezone.utc)
                    r["status"] = RunStatus.RUNNING.value
                    r["started_at"] = now.isoformat()
                    r["worker_pid"] = int(worker_pid if worker_pid is not None else os.getpid())
                    if lease_seconds is not None:
                        r["lease_expires_at"] = datetime.fromtimestamp(
                            now.timestamp() + float(lease_seconds), tz=timezone.utc
                        ).isoformat()
                    runs[i] = r
                    self._save_runs(runs)
                    return ForecastRunRecord(**r)
            raise KeyError(f"Run {run_id!r} not found.")

    def complete_with_forecast(
        self,
        run_id: str,
        fc_df: pd.DataFrame,
        duration_seconds: float,
        fallback_used: bool = False,
        fallback_model: str | None = None,
        expected_worker_pid: int | None = None,
    ) -> ForecastRunRecord:
        validate_forecast_df(fc_df, expected_horizon=int(len(fc_df)))
        self.forecasts_dir.mkdir(parents=True, exist_ok=True)

        with locked_state_file(self.runs_path):
            runs = self._load_runs()
            for i, r in enumerate(runs):
                if r["run_id"] == run_id:
                    if r["status"] != RunStatus.RUNNING.value:
                        raise InvalidStateTransitionError(
                            f"Cannot complete run {run_id!r}; expected RUNNING, got {r['status']}."
                        )
                    if expected_worker_pid is not None and r.get("worker_pid") not in (None, expected_worker_pid):
                        raise InvalidStateTransitionError(
                            f"Worker PID mismatch for run {run_id!r}; ownership belongs to {r.get('worker_pid')}."
                        )
                    rec = ForecastRunRecord(**r)
                    validate_forecast_df(fc_df, expected_horizon=rec.horizon)
                    out_path = self.forecasts_dir / f"{rec.run_id}.json"
                    rec.status = RunStatus.COMPLETED.value
                    rec.completed_at = datetime.now(timezone.utc).isoformat()
                    rec.duration_seconds = round(duration_seconds, 4)
                    rec.output_artifact_path = str(out_path.name)
                    rec.fallback_used = fallback_used
                    rec.fallback_model = fallback_model

                    payload = {
                        "provenance": rec.to_dict(),
                        "forecasts": fc_df.assign(
                            forecast_origin=lambda d: d["forecast_origin"].astype(str),
                            target_timestamp=lambda d: d["target_timestamp"].astype(str),
                        ).to_dict(orient="records"),
                    }
                    atomic_write_json(out_path, payload)
                    runs[i] = rec.to_dict()
                    self._save_runs(runs)
                    return rec
            raise KeyError(f"Run {run_id!r} not found.")

    def mark_failed(
        self,
        run_id: str,
        reason: str,
        duration_seconds: float,
        expected_worker_pid: int | None = None,
    ) -> ForecastRunRecord:
        with locked_state_file(self.runs_path):
            runs = self._load_runs()
            for i, r in enumerate(runs):
                if r["run_id"] == run_id:
                    if r["status"] not in {RunStatus.QUEUED.value, RunStatus.RUNNING.value}:
                        raise InvalidStateTransitionError(
                            f"Cannot fail run {run_id!r}; run is already in terminal state {r['status']}."
                        )
                    if expected_worker_pid is not None and r.get("worker_pid") not in (None, expected_worker_pid):
                        raise InvalidStateTransitionError(
                            f"Worker PID mismatch for run {run_id!r}; ownership belongs to {r.get('worker_pid')}."
                        )
                    rec = ForecastRunRecord(**r)
                    rec.status = RunStatus.FAILED.value
                    rec.completed_at = datetime.now(timezone.utc).isoformat()
                    rec.duration_seconds = round(duration_seconds, 4)
                    rec.failure_reason = reason
                    runs[i] = rec.to_dict()
                    self._save_runs(runs)
                    return rec
            raise KeyError(f"Run {run_id!r} not found.")

    def _run_in_subprocess(
        self,
        forecaster: BaseForecaster,
        history_df: pd.DataFrame,
        origin_iso: str,
        horizon: int,
        timestamp_column: str,
        target_column: str,
        timeout_seconds: float,
    ) -> pd.DataFrame:
        try:
            pickle.dumps(forecaster)
        except Exception as exc:
            raise ValueError(
                "Timed execution requires a picklable forecaster for isolated subprocess execution."
            ) from exc

        ctx = multiprocessing.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe(duplex=False)
        proc = ctx.Process(
            target=_subprocess_predict_worker,
            args=(child_conn, forecaster, history_df, origin_iso, horizon, timestamp_column, target_column),
            daemon=True,
        )
        proc.start()
        child_conn.close()
        try:
            if parent_conn.poll(timeout_seconds):
                msg = parent_conn.recv()
                proc.join(timeout=2.0)
            else:
                # Explicitly terminate and confirm exit before returning or retrying
                proc.terminate()
                proc.join(timeout=2.0)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=2.0)
                raise ForecastTimeoutError(
                    f"Forecast subprocess timed out after {timeout_seconds}s and was terminated (exitcode={proc.exitcode})."
                )
        finally:
            parent_conn.close()
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.0)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=1.0)

        if msg[0] == "ok":
            return msg[1]
        exc_name, exc_detail = msg[1], msg[2]
        if exc_name in {"ValueError", "TypeError", "KeyError"}:
            raise ValueError(f"{exc_name}: {exc_detail}")
        raise RuntimeError(f"{exc_name}: {exc_detail}")

    def execute_run(
        self,
        run_id: str,
        forecaster: BaseForecaster,
        history_df: pd.DataFrame,
        timestamp_column: str = "timestamp",
        target_column: str = "demand",
        timeout_seconds: float | None = None,
        max_retries: int = 0,
        retry_backoff_seconds: float = 0.0,
        worker_pool: IsolatedForecastWorkerPool | None = None,
    ) -> tuple[ForecastRunRecord, pd.DataFrame | None]:
        """Execute a QUEUED run through RUNNING -> COMPLETED / FAILED with subprocess timeout & bounded retries."""
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        if timeout_seconds is not None and timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0.")

        lease_s = (timeout_seconds * (max_retries + 1) + 10.0) if timeout_seconds is not None else None
        rec = self.mark_running(run_id, lease_seconds=lease_s)
        t0 = time.perf_counter()
        last_exc: Exception | None = None

        for attempt in range(max_retries + 1):
            try:
                if timeout_seconds is not None:
                    if worker_pool is not None:
                        fc_df = worker_pool.execute(
                            forecaster=forecaster,
                            history_df=history_df,
                            origin_iso=rec.forecast_origin,
                            horizon=rec.horizon,
                            timestamp_column=timestamp_column,
                            target_column=target_column,
                            timeout_seconds=timeout_seconds,
                        )
                    else:
                        fc_df = self._run_in_subprocess(
                            forecaster=forecaster,
                            history_df=history_df,
                            origin_iso=rec.forecast_origin,
                            horizon=rec.horizon,
                            timestamp_column=timestamp_column,
                            target_column=target_column,
                            timeout_seconds=timeout_seconds,
                        )
                else:
                    fc_df = forecaster.predict_horizon(
                        history_df=history_df,
                        origin_timestamp=pd.Timestamp(rec.forecast_origin),
                        horizon=rec.horizon,
                        timestamp_column=timestamp_column,
                        target_column=target_column,
                    )

                completed = self.complete_with_forecast(
                    run_id=rec.run_id,
                    fc_df=fc_df,
                    duration_seconds=time.perf_counter() - t0,
                    expected_worker_pid=rec.worker_pid,
                )
                return completed, fc_df
            except (ValueError, TypeError, KeyError, InvalidStateTransitionError) as exc:
                # Permanent validation/input/state errors must never be retried
                last_exc = exc
                break
            except Exception as exc:
                last_exc = exc
                if attempt < max_retries and retry_backoff_seconds > 0:
                    time.sleep(retry_backoff_seconds * (2**attempt))

        # Clean up any stray artifact for this run_id if present
        stray_artifact = self.forecasts_dir / f"{rec.run_id}.json"
        if stray_artifact.exists():
            stray_artifact.unlink(missing_ok=True)

        failed = self.mark_failed(
            run_id=rec.run_id,
            reason=f"{type(last_exc).__name__}: {last_exc}",
            duration_seconds=time.perf_counter() - t0,
            expected_worker_pid=rec.worker_pid,
        )
        return failed, None

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        for r in self._load_runs():
            if r["run_id"] == run_id:
                return r
        return None

    def list_runs(self, status: str | None = None, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        runs = list(reversed(self._load_runs()))
        if status is not None:
            runs = [r for r in runs if r["status"] == status]
        return runs[offset : offset + limit]
