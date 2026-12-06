"""Explainable operational alert engine with deduplication, cooldowns, and lifecycle."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any

import pandas as pd

from energicore.operations.anomaly_detection import AnomalyRecord


class AlertStatus(str, Enum):
    OPEN = "OPEN"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    RESOLVED = "RESOLVED"
    DISMISSED = "DISMISSED"


@dataclass
class OperationalAlert:
    """Structured operational alert with traceable evidence and investigation guidance."""

    alert_id: str
    alert_type: str
    severity: str
    created_at: str
    event_timestamp: str
    title: str
    explanation: str
    observed_value: float
    expected_value: float | None
    supporting_evidence: dict[str, Any]
    recommended_investigation: str
    source_module: str
    status: str = AlertStatus.OPEN.value

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _make_alert_id(alert_type: str, event_ts: str, source_module: str) -> str:
    raw = f"{alert_type}|{event_ts}|{source_module}".encode("utf-8")
    return f"alt_{hashlib.sha256(raw).hexdigest()[:12]}"


class AlertEngine:
    """Converts peak-risk and anomaly events into deduplicated operational alerts."""

    def __init__(self, cooldown_hours: int = 6) -> None:
        self.cooldown_hours = cooldown_hours
        self.alerts: dict[str, OperationalAlert] = {}
        self._last_emitted: dict[str, pd.Timestamp] = {}
        self.suppressed_duplicates: int = 0

    def _can_emit(self, alert_type: str, event_ts: pd.Timestamp) -> bool:
        last_ts = self._last_emitted.get(alert_type)
        if last_ts is not None:
            diff_h = abs((event_ts - last_ts).total_seconds()) / 3600.0
            if diff_h < self.cooldown_hours:
                self.suppressed_duplicates += 1
                return False
        self._last_emitted[alert_type] = event_ts
        return True

    def ingest_peak_prediction(self, peak_pred: dict[str, Any]) -> OperationalAlert | None:
        """Emit PEAK_LOAD_WARNING or PEAK_LOAD_CRITICAL if peak risk is HIGH or CRITICAL."""
        risk = peak_pred["peak_risk_level"]
        if risk not in {"HIGH", "CRITICAL"}:
            return None

        atype = "PEAK_LOAD_CRITICAL" if risk == "CRITICAL" else "PEAK_LOAD_WARNING"
        ev_ts = pd.Timestamp(peak_pred["predicted_peak_timestamp"])
        if not self._can_emit(atype, ev_ts):
            return None

        alert = OperationalAlert(
            alert_id=_make_alert_id(atype, ev_ts.isoformat(), "peak_load"),
            alert_type=atype,
            severity=risk,
            created_at=datetime.now(timezone.utc).isoformat(),
            event_timestamp=ev_ts.isoformat(),
            title=f"{risk} 24h Peak Load Forecast ({peak_pred['predicted_peak_value']:,.0f} kWh)",
            explanation=(
                f"Predicted 24h maximum demand of {peak_pred['predicted_peak_value']:,.1f} kWh "
                f"at {ev_ts.isoformat()} exceeds {risk} threshold "
                f"({peak_pred['peak_deviation_percentage']:+.2f}% vs 7-day baseline peak)."
            ),
            observed_value=float(peak_pred["predicted_peak_value"]),
            expected_value=float(peak_pred["recent_baseline_peak"]),
            supporting_evidence=peak_pred,
            recommended_investigation=(
                "Consider reviewing scheduled high-load operations and reserve capacity "
                "prior to the predicted peak window."
            ),
            source_module="operations.peak_load",
        )
        self.alerts[alert.alert_id] = alert
        return alert

    def ingest_anomalies(self, records: list[AnomalyRecord]) -> list[OperationalAlert]:
        """Convert anomaly records into deduplicated operational alerts."""
        emitted: list[OperationalAlert] = []
        type_map = {
            "SPIKE": "UNEXPECTED_DEMAND_SPIKE",
            "RESIDUAL_SPIKE": "FORECAST_DEVIATION",
            "DROP": "UNEXPECTED_DEMAND_DROP",
            "RESIDUAL_DROP": "FORECAST_DEVIATION",
            "PERSISTENT_ANOMALY": "PERSISTENT_ANOMALY",
            "ISOLATION_OUTLIER": "UNEXPECTED_DEMAND_SPIKE",
        }
        for rec in sorted(records, key=lambda r: r.timestamp):
            atype = type_map.get(rec.anomaly_type, "FORECAST_DEVIATION")
            ev_ts = pd.Timestamp(rec.timestamp)
            if not self._can_emit(atype, ev_ts):
                continue

            alert = OperationalAlert(
                alert_id=_make_alert_id(atype, rec.timestamp, rec.detection_method),
                alert_type=atype,
                severity=rec.severity,
                created_at=datetime.now(timezone.utc).isoformat(),
                event_timestamp=rec.timestamp,
                title=f"{atype.replace('_', ' ').title()} at {rec.timestamp}",
                explanation=rec.explanation,
                observed_value=rec.observed_value,
                expected_value=rec.expected_value,
                supporting_evidence=rec.to_dict(),
                recommended_investigation=(
                    "Statistical signal detected; consider verifying metering telemetry "
                    "and recent operational load changes."
                ),
                source_module=f"operations.anomaly_detection.{rec.detection_method}",
            )
            self.alerts[alert.alert_id] = alert
            emitted.append(alert)
        return emitted

    def transition_status(self, alert_id: str, new_status: AlertStatus) -> OperationalAlert:
        if alert_id not in self.alerts:
            raise KeyError(f"Alert '{alert_id}' not found.")
        self.alerts[alert_id].status = new_status.value
        return self.alerts[alert_id]

    def get_alerts(self, status: str | None = None) -> list[dict[str, Any]]:
        vals = list(self.alerts.values())
        if status is not None:
            vals = [a for a in vals if a.status == status]
        return [a.to_dict() for a in sorted(vals, key=lambda a: a.event_timestamp, reverse=True)]

    def metrics(self) -> dict[str, Any]:
        total_emitted = len(self.alerts)
        total_seen = total_emitted + self.suppressed_duplicates
        sev_counts: dict[str, int] = {}
        type_counts: dict[str, int] = {}
        for a in self.alerts.values():
            sev_counts[a.severity] = sev_counts.get(a.severity, 0) + 1
            type_counts[a.alert_type] = type_counts.get(a.alert_type, 0) + 1
        return {
            "alerts_emitted": total_emitted,
            "suppressed_duplicates": self.suppressed_duplicates,
            "duplicate_suppression_rate_pct": (
                round(self.suppressed_duplicates / total_seen * 100.0, 2) if total_seen > 0 else 0.0
            ),
            "by_severity": sev_counts,
            "by_type": type_counts,
        }
