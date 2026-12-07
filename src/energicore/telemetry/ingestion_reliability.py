"""Idempotent batch-level telemetry ingestion tracking and quality classification."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from energicore.operations.state_store import (
    atomic_write_json,
    locked_state_file,
    read_json_list,
)
from energicore.telemetry.schemas import TELEMETRY_SCHEMA_VERSION, TelemetryIngestionReport


@dataclass(frozen=True)
class BatchIngestionSummary:
    """Structured batch-level summary distinguishing accepted, rejected, skipped, duplicate, and delayed records."""

    batch_id: str
    payload_sha256: str
    source_id: str
    source_type: str
    is_synthetic: bool
    schema_version: str
    ingestion_timestamp: str
    total_records: int
    accepted_records: int
    rejected_records: int
    skipped_records: int
    duplicate_records: int
    delayed_records: int
    data_freshness_hours: float | None
    is_idempotent_replay: bool
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_records_sha256(records: list[dict[str, Any]]) -> str:
    payload = json.dumps(records, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def count_delayed_records(
    df: pd.DataFrame,
    max_staleness_hours: float = 2.0,
    reference_now: datetime | None = None,
) -> tuple[int, float | None]:
    """Count late-arriving records and compute latest data freshness in hours."""
    if df.empty or "timestamp" not in df.columns:
        return 0, None
    ts = pd.to_datetime(df["timestamp"], utc=True, errors="coerce").dropna()
    if ts.empty:
        return 0, None

    now_utc = pd.Timestamp(reference_now or datetime.now(timezone.utc))
    if now_utc.tzinfo is None:
        now_utc = now_utc.tz_localize("UTC")
    else:
        now_utc = now_utc.tz_convert("UTC")

    freshness_hours = max(0.0, float((now_utc - ts.max()).total_seconds() / 3600.0))

    delayed = 0
    if "collection_timestamp" in df.columns:
        coll = pd.to_datetime(df["collection_timestamp"], utc=True, errors="coerce")
        valid_mask = coll.notna() & pd.to_datetime(df["timestamp"], utc=True, errors="coerce").notna()
        if valid_mask.any():
            lag_h = (coll[valid_mask] - pd.to_datetime(df.loc[valid_mask, "timestamp"], utc=True)).dt.total_seconds() / 3600.0
            delayed = int((lag_h > max_staleness_hours).sum())
    return delayed, round(freshness_hours, 4)


class TelemetryIngestionStore:
    """File-backed idempotent batch tracker with bounded retention for telemetry ingestion reliability."""

    def __init__(
        self,
        state_dir: Path,
        max_retained_batches: int = 1000,
        retention_days: int | None = 30,
    ) -> None:
        if max_retained_batches < 1:
            raise ValueError("max_retained_batches must be >= 1.")
        if retention_days is not None and retention_days < 0:
            raise ValueError("retention_days must be >= 0 or None.")
        self.state_dir = state_dir
        self.batches_path = state_dir / "telemetry_batches.json"
        self.max_retained_batches = int(max_retained_batches)
        self.retention_days = retention_days

    def _compact_batches(self, entries: list[dict[str, Any]], now_utc: datetime) -> list[dict[str, Any]]:
        retained = entries
        if self.retention_days is not None:
            cutoff = now_utc - timedelta(days=self.retention_days)
            kept: list[dict[str, Any]] = []
            for item in retained:
                ts_raw = item.get("ingestion_timestamp")
                try:
                    ts = datetime.fromisoformat(str(ts_raw))
                    if ts.tzinfo is None:
                        ts = ts.replace(tzinfo=timezone.utc)
                    if ts >= cutoff:
                        kept.append(item)
                except Exception:
                    kept.append(item)
            retained = kept
        if len(retained) > self.max_retained_batches:
            retained = retained[-self.max_retained_batches :]
        return retained

    def list_retained_batches(self) -> list[dict[str, Any]]:
        """Return currently retained batch summaries under lock."""
        with locked_state_file(self.batches_path):
            return read_json_list(self.batches_path)

    def record_batch(
        self,
        batch_id: str,
        payload_sha256: str,
        report: TelemetryIngestionReport,
        aligned_df: pd.DataFrame,
        source_type: str = "api",
        max_staleness_hours: float = 2.0,
        reference_now: datetime | None = None,
    ) -> BatchIngestionSummary:
        """Record a validated ingestion batch idempotently within the retained history window."""
        now_dt = reference_now or datetime.now(timezone.utc)
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)
        now_iso = now_dt.isoformat()
        delayed_count, freshness_h = count_delayed_records(
            aligned_df, max_staleness_hours=max_staleness_hours, reference_now=now_dt
        )

        with locked_state_file(self.batches_path):
            existing = self._compact_batches(read_json_list(self.batches_path), now_dt)
            for item in existing:
                if item.get("batch_id") == batch_id or item.get("payload_sha256") == payload_sha256:
                    return BatchIngestionSummary(
                        batch_id=batch_id,
                        payload_sha256=payload_sha256,
                        source_id=report.source_identifier,
                        source_type=source_type,
                        is_synthetic=report.is_synthetic,
                        schema_version=TELEMETRY_SCHEMA_VERSION,
                        ingestion_timestamp=now_iso,
                        total_records=report.record_count,
                        accepted_records=0,
                        rejected_records=0,
                        skipped_records=report.record_count,
                        duplicate_records=report.record_count,
                        delayed_records=0,
                        data_freshness_hours=freshness_h,
                        is_idempotent_replay=True,
                        errors=[],
                    )

            summary = BatchIngestionSummary(
                batch_id=batch_id,
                payload_sha256=payload_sha256,
                source_id=report.source_identifier,
                source_type=source_type,
                is_synthetic=report.is_synthetic,
                schema_version=TELEMETRY_SCHEMA_VERSION,
                ingestion_timestamp=now_iso,
                total_records=report.record_count,
                accepted_records=report.accepted_record_count,
                rejected_records=report.rejected_record_count,
                skipped_records=0,
                duplicate_records=report.duplicate_count,
                delayed_records=delayed_count,
                data_freshness_hours=freshness_h,
                is_idempotent_replay=False,
                errors=list(report.validation_errors),
            )
            existing.append(summary.to_dict())
            existing = self._compact_batches(existing, now_dt)
            atomic_write_json(self.batches_path, existing)
            return summary
