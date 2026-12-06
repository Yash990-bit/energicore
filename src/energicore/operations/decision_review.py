"""Phase 8.6 Uncertainty communication & auditable human-in-the-loop decision review."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from energicore.forecasting.base import validate_forecast_df
from energicore.operations.state_store import (
    atomic_write_json,
    locked_state_file,
    read_json_list,
)


class OperatorAction(str, Enum):
    PENDING_REVIEW = "PENDING_REVIEW"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


@dataclass
class DecisionReviewRecord:
    review_id: str
    run_id: str
    dataset_id: str
    model_id: str
    forecast_origin: str
    horizon: int
    peak_predicted: float
    peak_risk_level: str
    calibration_status: str
    empirical_picp: float | None
    nominal_coverage: float | None
    undercoverage_warning: bool
    warnings: list[str]
    recommendation: str
    status: str = OperatorAction.PENDING_REVIEW.value
    operator_id: str | None = None
    operator_notes: str | None = None
    reviewed_at: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    execution_mode: str = "human_review_simulation"
    autonomous_control_issued: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DecisionReviewStore:
    """Auditable human-in-the-loop decision review store (recommendations separate from actions)."""

    def __init__(self, reviews_path: Path) -> None:
        self.reviews_path = reviews_path

    def _load(self) -> list[dict[str, Any]]:
        return read_json_list(self.reviews_path)

    def _save(self, records: list[dict[str, Any]]) -> None:
        atomic_write_json(self.reviews_path, records)

    def create_review_item(
        self,
        run_id: str,
        dataset_id: str,
        model_id: str,
        forecast_df: pd.DataFrame,
        peak_risk_level: str,
        calibration_status: str = "UNAVAILABLE",
        empirical_picp: float | None = None,
        nominal_coverage: float | None = None,
        extra_warnings: list[str] | None = None,
    ) -> DecisionReviewRecord:
        """Validate forecast integrity and create an auditable operator review record."""
        if forecast_df is None or forecast_df.empty:
            raise ValueError("Cannot submit empty forecast to decision-support review.")
        validate_forecast_df(forecast_df, expected_horizon=len(forecast_df))
        preds = forecast_df["predicted_demand"].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(preds)):
            raise ValueError("Invalid non-finite forecast cannot enter decision-support workflow.")

        warnings = list(extra_warnings or [])
        undercoverage_warning = False
        if calibration_status in {"UNAVAILABLE", "STALE"}:
            warnings.append(f"Calibration status is {calibration_status}; interval reliability unverified.")
        elif empirical_picp is not None and nominal_coverage is not None and empirical_picp < nominal_coverage - 0.05:
            undercoverage_warning = True
            warnings.append(
                f"Historical empirical coverage ({empirical_picp:.2%}) is below nominal ({nominal_coverage:.0%})."
            )

        peak_val = round(float(np.max(preds)), 4)
        origin = str(forecast_df["forecast_origin"].iloc[0])
        recommendation = (
            f"Advisory: Review {peak_risk_level} peak ({peak_val:.1f}) from {model_id} "
            f"(calibration={calibration_status}). No autonomous grid action issued."
        )

        rec = DecisionReviewRecord(
            review_id=f"rev_{uuid.uuid4().hex[:12]}",
            run_id=run_id,
            dataset_id=dataset_id,
            model_id=model_id,
            forecast_origin=origin,
            horizon=len(forecast_df),
            peak_predicted=peak_val,
            peak_risk_level=peak_risk_level,
            calibration_status=calibration_status,
            empirical_picp=empirical_picp,
            nominal_coverage=nominal_coverage,
            undercoverage_warning=undercoverage_warning,
            warnings=warnings,
            recommendation=recommendation,
        )
        with locked_state_file(self.reviews_path):
            records = self._load()
            records.append(rec.to_dict())
            self._save(records)
        return rec

    def record_operator_action(
        self,
        review_id: str,
        operator_id: str,
        action: OperatorAction,
        notes: str | None = None,
    ) -> DecisionReviewRecord:
        if action == OperatorAction.PENDING_REVIEW:
            raise ValueError("Operator action must be ACKNOWLEDGED, APPROVED, or REJECTED.")
        if not operator_id or not operator_id.strip():
            raise ValueError("operator_id is required for auditable review.")

        with locked_state_file(self.reviews_path):
            records = self._load()
            for r in records:
                if r["review_id"] == review_id:
                    r["status"] = action.value
                    r["operator_id"] = operator_id.strip()
                    r["operator_notes"] = notes
                    r["reviewed_at"] = datetime.now(timezone.utc).isoformat()
                    self._save(records)
                    return DecisionReviewRecord(**r)
        raise KeyError(f"Review item {review_id!r} not found.")

    def list_reviews(self, status: str | None = None, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        records = list(reversed(self._load()))
        if status is not None:
            records = [r for r in records if r["status"] == status]
        return records[offset : offset + limit]
