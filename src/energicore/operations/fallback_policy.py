"""Phase 8.5 Policy-driven safe fallback and failure management for forecasting."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from energicore.forecasting.base import BaseForecaster, validate_forecast_df
from energicore.operations.state_store import (
    atomic_write_json,
    locked_state_file,
    read_json_list,
)


@dataclass(frozen=True)
class FallbackEvent:
    event_id: str
    run_id: str
    original_model: str
    fallback_model: str | None
    failure_reason: str
    policy_name: str
    timestamp: str
    output_generated: bool
    status: str  # "FALLBACK_APPLIED" | "SAFE_FAILURE"
    graceful_recovery: bool = False  # Never claim SAFE_FAILURE is graceful recovery

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FallbackPolicyManager:
    """Executes forecasting through an explicit, configured fallback hierarchy."""

    def __init__(
        self,
        policy_name: str,
        preferred_models: list[str],
        events_path: Path | None = None,
    ) -> None:
        self.policy_name = policy_name
        self.preferred_models = preferred_models
        self.events_path = events_path

    def _record_event(self, event: FallbackEvent) -> None:
        if self.events_path is None:
            return
        with locked_state_file(self.events_path):
            existing = read_json_list(self.events_path)
            existing.append(event.to_dict())
            atomic_write_json(self.events_path, existing)

    def list_events(self, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        if self.events_path is None or not self.events_path.exists():
            return []
        events = list(reversed(read_json_list(self.events_path)))
        return events[offset : offset + limit]

    def execute_with_fallback(
        self,
        run_id: str,
        primary_model_id: str,
        model_factories: dict[str, Callable[[], BaseForecaster]],
        history_df: pd.DataFrame,
        origin_timestamp: pd.Timestamp,
        horizon: int = 24,
        timestamp_column: str = "timestamp",
        target_column: str = "demand",
    ) -> dict[str, Any]:
        """Try `primary_model_id` then configured fallback models; return explicit SAFE_FAILURE if all fail."""
        candidates = [primary_model_id] + [m for m in self.preferred_models if m != primary_model_id]
        failure_reasons: list[str] = []

        for idx, model_id in enumerate(candidates):
            factory = model_factories.get(model_id)
            if factory is None:
                failure_reasons.append(f"{model_id}: model factory unavailable")
                continue
            try:
                forecaster = factory()
                fc_df = forecaster.predict_horizon(
                    history_df=history_df,
                    origin_timestamp=origin_timestamp,
                    horizon=horizon,
                    timestamp_column=timestamp_column,
                    target_column=target_column,
                )
                validate_forecast_df(fc_df, expected_horizon=horizon)
                preds = fc_df["predicted_demand"].to_numpy(dtype=np.float64)
                if not np.all(np.isfinite(preds)):
                    raise ValueError("Forecast contains non-finite values.")

                if idx == 0:
                    return {
                        "status": "PRIMARY_SUCCEEDED",
                        "selected_model": model_id,
                        "fallback_used": False,
                        "forecast_df": fc_df,
                        "fallback_event": None,
                    }

                event = FallbackEvent(
                    event_id=f"fb_{uuid.uuid4().hex[:12]}",
                    run_id=run_id,
                    original_model=primary_model_id,
                    fallback_model=model_id,
                    failure_reason="; ".join(failure_reasons),
                    policy_name=self.policy_name,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    output_generated=True,
                    status="FALLBACK_APPLIED",
                    graceful_recovery=False,
                )
                self._record_event(event)
                return {
                    "status": "FALLBACK_APPLIED",
                    "selected_model": model_id,
                    "fallback_used": True,
                    "forecast_df": fc_df,
                    "fallback_event": event.to_dict(),
                }
            except Exception as exc:
                failure_reasons.append(f"{model_id}: {type(exc).__name__}: {exc}")

        safe_fail_event = FallbackEvent(
            event_id=f"fb_{uuid.uuid4().hex[:12]}",
            run_id=run_id,
            original_model=primary_model_id,
            fallback_model=None,
            failure_reason="; ".join(failure_reasons),
            policy_name=self.policy_name,
            timestamp=datetime.now(timezone.utc).isoformat(),
            output_generated=False,
            status="SAFE_FAILURE",
            graceful_recovery=False,
        )
        self._record_event(safe_fail_event)
        return {
            "status": "SAFE_FAILURE",
            "selected_model": None,
            "fallback_used": False,
            "forecast_df": None,
            "fallback_event": safe_fail_event.to_dict(),
        }
