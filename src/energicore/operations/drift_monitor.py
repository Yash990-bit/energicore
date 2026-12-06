"""Phase 8.4 & 8.5 Production drift event store and delayed ground-truth quality monitoring."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from energicore.evaluation.metrics import compute_all_metrics
from energicore.observability.data_drift import detect_feature_drift
from energicore.operations.state_store import (
    atomic_write_json,
    locked_state_file,
    read_json_list,
)


class DriftSeverity(str, Enum):
    NORMAL = "NORMAL"
    WARNING = "WARNING"
    DRIFT_DETECTED = "DRIFT_DETECTED"
    CRITICAL = "CRITICAL"


@dataclass(frozen=True)
class DriftEvent:
    event_id: str
    dataset_id: str
    model_id: str
    detection_time: str
    reference_window: str
    current_window: str
    detection_method: str
    measured_value: float | None
    threshold: float
    severity: str
    evidence: dict[str, Any]
    recommended_action: str
    auto_retrain_triggered: bool = False
    drift_implies_model_failure: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DriftEventStore:
    """Persists production drift detection events with severity and operator recommendations."""

    def __init__(self, events_path: Path) -> None:
        self.events_path = events_path

    def _load(self) -> list[dict[str, Any]]:
        return read_json_list(self.events_path)

    def _save(self, events: list[dict[str, Any]]) -> None:
        atomic_write_json(self.events_path, events)

    def evaluate_and_record(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        columns: list[str],
        dataset_id: str,
        model_id: str,
        reference_window: str,
        current_window: str,
        warning_psi: float = 0.10,
        drift_psi: float = 0.25,
        critical_psi: float = 0.50,
        ks_alpha: float = 0.01,
        min_samples: int = 30,
    ) -> DriftEvent:
        drift_res = detect_feature_drift(
            reference_df=reference_df,
            current_df=current_df,
            columns=columns,
            psi_warning_threshold=warning_psi,
            psi_drift_threshold=drift_psi,
            ks_alpha=ks_alpha,
            min_samples=min_samples,
        )

        psi_vals = [
            f.get("psi")
            for f in drift_res["features"].values()
            if isinstance(f, dict) and f.get("psi") is not None
        ]
        max_psi = max(psi_vals) if psi_vals else None

        if max_psi is not None and max_psi >= critical_psi:
            severity = DriftSeverity.CRITICAL.value
            threshold_used = critical_psi
            action = "Inspect upstream demand shift and delayed actual error before deciding whether recalibration is needed."
        elif drift_res["overall_status"] == "DRIFT_DETECTED":
            severity = DriftSeverity.DRIFT_DETECTED.value
            threshold_used = drift_psi
            action = "Investigate feature/target distribution shift; do not auto-retrain without delayed actual verification."
        elif drift_res["overall_status"] == "WARNING":
            severity = DriftSeverity.WARNING.value
            threshold_used = warning_psi
            action = "Monitor upcoming forecast origins and delayed actual residuals."
        else:
            severity = DriftSeverity.NORMAL.value
            threshold_used = warning_psi
            action = "No statistical drift detected; continue standard monitoring."

        event = DriftEvent(
            event_id=f"drift_{uuid.uuid4().hex[:12]}",
            dataset_id=dataset_id,
            model_id=model_id,
            detection_time=datetime.now(timezone.utc).isoformat(),
            reference_window=reference_window,
            current_window=current_window,
            detection_method="PSI_and_KS_2samp",
            measured_value=round(float(max_psi), 4) if max_psi is not None else None,
            threshold=threshold_used,
            severity=severity,
            evidence=drift_res,
            recommended_action=action,
        )
        with locked_state_file(self.events_path):
            events = self._load()
            events.append(event.to_dict())
            self._save(events)
        return event

    def list_events(self, severity: str | None = None, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        events = list(reversed(self._load()))
        if severity is not None:
            events = [e for e in events if e["severity"] == severity]
        return events[offset : offset + limit]


def evaluate_delayed_actuals(
    forecasts_df: pd.DataFrame,
    actuals_df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    actual_col: str = "demand",
    unit: str = "MW",
    as_of: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Compute online forecast quality strictly on realized past actuals (no future target leakage)."""
    if forecasts_df.empty or actuals_df.empty:
        return {"status": "INSUFFICIENT_ACTUALS", "n_matched": 0}

    fc = forecasts_df.copy()
    fc["target_timestamp"] = pd.to_datetime(fc["target_timestamp"])
    dedup_cols = [c for c in ["forecast_origin", "target_timestamp", "horizon"] if c in fc.columns]
    if dedup_cols:
        fc = fc.drop_duplicates(subset=dedup_cols, keep="last")

    act = actuals_df[[timestamp_col, actual_col]].copy()
    act[timestamp_col] = pd.to_datetime(act[timestamp_col])
    act = act.sort_values(timestamp_col).drop_duplicates(subset=[timestamp_col], keep="last")

    if as_of is not None:
        cutoff = pd.Timestamp(as_of)
        act = act[act[timestamp_col] <= cutoff]
        fc = fc[fc["target_timestamp"] <= cutoff]

    merged = fc.merge(
        act.rename(columns={timestamp_col: "target_timestamp", actual_col: "realized_demand"}),
        on="target_timestamp",
        how="inner",
    ).dropna(subset=["realized_demand", "predicted_demand"])

    if merged.empty:
        return {"status": "INSUFFICIENT_ACTUALS", "n_matched": 0}

    metrics = compute_all_metrics(merged["realized_demand"], merged["predicted_demand"], unit=unit)
    metrics["status"] = "EVALUATED"
    metrics["n_matched"] = int(len(merged))
    return metrics
