"""Phase 8.2 Reproducible forecast execution orchestration and run lifecycle."""

from __future__ import annotations

import hashlib
import json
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
        """Mark any RUNNING runs older than `timeout_seconds` as FAILED (startup/crash recovery)."""
        now = datetime.now(timezone.utc)
        recovered = 0
        with locked_state_file(self.runs_path):
            runs = self._load_runs()
            for r in runs:
                if r["status"] == RunStatus.RUNNING.value and r.get("started_at"):
                    started = datetime.fromisoformat(r["started_at"])
                    elapsed = (now - started).total_seconds()
                    if elapsed >= timeout_seconds:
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

    def mark_running(self, run_id: str) -> ForecastRunRecord:
        with locked_state_file(self.runs_path):
            runs = self._load_runs()
            for i, r in enumerate(runs):
                if r["run_id"] == run_id:
                    if r["status"] != RunStatus.QUEUED.value:
                        raise ValueError(f"Run {run_id!r} must be QUEUED to start; got {r['status']}.")
                    r["status"] = RunStatus.RUNNING.value
                    r["started_at"] = datetime.now(timezone.utc).isoformat()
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
    ) -> ForecastRunRecord:
        rec_dict = self.get_run(run_id)
        if rec_dict is None:
            raise KeyError(f"Run {run_id!r} not found.")
        rec = ForecastRunRecord(**rec_dict)
        validate_forecast_df(fc_df, expected_horizon=rec.horizon)

        self.forecasts_dir.mkdir(parents=True, exist_ok=True)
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
        self._update_run(rec)
        return rec

    def mark_failed(self, run_id: str, reason: str, duration_seconds: float) -> ForecastRunRecord:
        rec_dict = self.get_run(run_id)
        if rec_dict is None:
            raise KeyError(f"Run {run_id!r} not found.")
        rec = ForecastRunRecord(**rec_dict)
        rec.status = RunStatus.FAILED.value
        rec.completed_at = datetime.now(timezone.utc).isoformat()
        rec.duration_seconds = round(duration_seconds, 4)
        rec.failure_reason = reason
        self._update_run(rec)
        return rec

    def execute_run(
        self,
        run_id: str,
        forecaster: BaseForecaster,
        history_df: pd.DataFrame,
        timestamp_column: str = "timestamp",
        target_column: str = "demand",
    ) -> tuple[ForecastRunRecord, pd.DataFrame | None]:
        """Execute a QUEUED run through RUNNING -> COMPLETED / FAILED with strict validation."""
        rec = self.mark_running(run_id)
        t0 = time.perf_counter()
        try:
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
            )
            return completed, fc_df
        except Exception as exc:
            failed = self.mark_failed(
                run_id=rec.run_id,
                reason=f"{type(exc).__name__}: {exc}",
                duration_seconds=time.perf_counter() - t0,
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
