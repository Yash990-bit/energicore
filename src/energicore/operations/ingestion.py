"""Phase 8.1 Production data ingestion, freshness SLA checks, and auditable ledger."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import pandas as pd

from energicore.data.external.base import compute_file_sha256
from energicore.data.external.validation import (
    normalize_hourly_series,
    validate_canonical_dataset,
)
from energicore.operations.state_store import (
    atomic_write_json,
    locked_state_file,
    read_json_list,
)


class IngestionStatus(str, Enum):
    INGESTION_SUCCESS = "INGESTION_SUCCESS"
    INGESTION_PARTIAL = "INGESTION_PARTIAL"
    INGESTION_REJECTED = "INGESTION_REJECTED"
    INGESTION_STALE = "INGESTION_STALE"
    INGESTION_FAILED = "INGESTION_FAILED"


@dataclass(frozen=True)
class IngestionReport:
    dataset_id: str
    series_id: str
    source: str
    ingestion_timestamp: str
    status: str
    unit: str
    expected_unit: str
    frequency: str
    timezone: str
    n_rows: int
    n_finite: int
    missing_count: int
    missing_timestamp_count: int
    duplicate_count: int
    invalid_count: int
    latest_timestamp: str | None
    data_freshness_hours: float | None
    max_staleness_hours: float
    file_checksum_sha256: str | None
    cleaning_operations: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def ingest_demand_dataframe(
    raw_df: pd.DataFrame,
    dataset_id: str,
    series_id: str,
    source: str,
    timestamp_col: str,
    value_col: str,
    unit: str,
    expected_unit: str = "MW",
    max_staleness_hours: float = 2.0,
    reference_now: pd.Timestamp | None = None,
    allow_negative: bool = False,
    file_checksum_sha256: str | None = None,
    ledger_path: Path | None = None,
) -> tuple[pd.DataFrame | None, IngestionReport]:
    """Ingest and validate incoming energy demand observations without silent interpolation."""
    now_ts = pd.Timestamp(reference_now) if reference_now is not None else pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
    if now_ts.tzinfo is not None:
        now_ts = now_ts.tz_convert(None)
    ingested_at = datetime.now(timezone.utc).isoformat()
    reasons: list[str] = []

    if unit != expected_unit:
        reasons.append(f"Unit mismatch: got {unit!r}, expected {expected_unit!r}.")
        report = IngestionReport(
            dataset_id=dataset_id,
            series_id=series_id,
            source=source,
            ingestion_timestamp=ingested_at,
            status=IngestionStatus.INGESTION_REJECTED.value,
            unit=unit,
            expected_unit=expected_unit,
            frequency="1h",
            timezone="UTC",
            n_rows=0,
            n_finite=0,
            missing_count=0,
            missing_timestamp_count=0,
            duplicate_count=0,
            invalid_count=0,
            latest_timestamp=None,
            data_freshness_hours=None,
            max_staleness_hours=max_staleness_hours,
            file_checksum_sha256=file_checksum_sha256,
            reasons=reasons,
        )
        _append_ledger(ledger_path, report)
        return None, report

    if raw_df is None or raw_df.empty:
        reasons.append("Input dataset is empty.")
        report = IngestionReport(
            dataset_id=dataset_id,
            series_id=series_id,
            source=source,
            ingestion_timestamp=ingested_at,
            status=IngestionStatus.INGESTION_REJECTED.value,
            unit=unit,
            expected_unit=expected_unit,
            frequency="1h",
            timezone="UTC",
            n_rows=0,
            n_finite=0,
            missing_count=0,
            missing_timestamp_count=0,
            duplicate_count=0,
            invalid_count=0,
            latest_timestamp=None,
            data_freshness_hours=None,
            max_staleness_hours=max_staleness_hours,
            file_checksum_sha256=file_checksum_sha256,
            reasons=reasons,
        )
        _append_ledger(ledger_path, report)
        return None, report

    if timestamp_col not in raw_df.columns or value_col not in raw_df.columns:
        reasons.append(f"Missing required columns: expected {timestamp_col!r} and {value_col!r}.")
        report = IngestionReport(
            dataset_id=dataset_id,
            series_id=series_id,
            source=source,
            ingestion_timestamp=ingested_at,
            status=IngestionStatus.INGESTION_REJECTED.value,
            unit=unit,
            expected_unit=expected_unit,
            frequency="1h",
            timezone="UTC",
            n_rows=0,
            n_finite=0,
            missing_count=0,
            missing_timestamp_count=0,
            duplicate_count=0,
            invalid_count=0,
            latest_timestamp=None,
            data_freshness_hours=None,
            max_staleness_hours=max_staleness_hours,
            file_checksum_sha256=file_checksum_sha256,
            reasons=reasons,
        )
        _append_ledger(ledger_path, report)
        return None, report

    try:
        canonical, stats = normalize_hourly_series(
            raw_df,
            timestamp_col=timestamp_col,
            value_col=value_col,
            series_id=series_id,
            unit=unit,
            source=source,
            allow_negative=allow_negative,
        )
        if canonical.empty:
            reasons.append("No valid timestamps remained after parsing.")
            report = IngestionReport(
                dataset_id=dataset_id,
                series_id=series_id,
                source=source,
                ingestion_timestamp=ingested_at,
                status=IngestionStatus.INGESTION_REJECTED.value,
                unit=unit,
                expected_unit=expected_unit,
                frequency="1h",
                timezone="UTC",
                n_rows=0,
                n_finite=0,
                missing_count=0,
                missing_timestamp_count=0,
                duplicate_count=stats["duplicate_count"],
                invalid_count=stats["invalid_value_count"],
                latest_timestamp=None,
                data_freshness_hours=None,
                max_staleness_hours=max_staleness_hours,
                file_checksum_sha256=file_checksum_sha256,
                cleaning_operations=stats["cleaning_operations"],
                reasons=reasons,
            )
            _append_ledger(ledger_path, report)
            return None, report

        validate_canonical_dataset(
            canonical,
            expected_frequency="1h",
            expected_unit=expected_unit,
            allow_negative=allow_negative,
        )
    except Exception as exc:
        reasons.append(f"Validation failed: {exc}")
        report = IngestionReport(
            dataset_id=dataset_id,
            series_id=series_id,
            source=source,
            ingestion_timestamp=ingested_at,
            status=IngestionStatus.INGESTION_REJECTED.value,
            unit=unit,
            expected_unit=expected_unit,
            frequency="1h",
            timezone="UTC",
            n_rows=0,
            n_finite=0,
            missing_count=0,
            missing_timestamp_count=0,
            duplicate_count=0,
            invalid_count=0,
            latest_timestamp=None,
            data_freshness_hours=None,
            max_staleness_hours=max_staleness_hours,
            file_checksum_sha256=file_checksum_sha256,
            reasons=reasons,
        )
        _append_ledger(ledger_path, report)
        return None, report

    latest_ts = pd.Timestamp(canonical["timestamp"].max())
    freshness_hours = round(float((now_ts - latest_ts).total_seconds() / 3600.0), 4)

    if stats["n_finite_observations"] == 0:
        status = IngestionStatus.INGESTION_REJECTED.value
        reasons.append("All demand values are missing or invalid.")
    elif freshness_hours > max_staleness_hours:
        status = IngestionStatus.INGESTION_STALE.value
        reasons.append(
            f"Latest observation ({latest_ts}) is stale by {freshness_hours:.2f}h (> {max_staleness_hours:.2f}h)."
        )
    elif stats["missing_value_count"] > 0 or stats["invalid_value_count"] > 0:
        status = IngestionStatus.INGESTION_PARTIAL.value
        reasons.append(
            f"Partial ingestion: {stats['missing_value_count']} missing and {stats['invalid_value_count']} invalid values exposed as NaN."
        )
    else:
        status = IngestionStatus.INGESTION_SUCCESS.value
        reasons.append("All observations valid, complete, and fresh within SLA.")

    report = IngestionReport(
        dataset_id=dataset_id,
        series_id=series_id,
        source=source,
        ingestion_timestamp=ingested_at,
        status=status,
        unit=unit,
        expected_unit=expected_unit,
        frequency="1h",
        timezone="UTC",
        n_rows=stats["n_observations"],
        n_finite=stats["n_finite_observations"],
        missing_count=stats["missing_value_count"],
        missing_timestamp_count=stats["missing_timestamp_count"],
        duplicate_count=stats["duplicate_count"],
        invalid_count=stats["invalid_value_count"],
        latest_timestamp=str(latest_ts),
        data_freshness_hours=freshness_hours,
        max_staleness_hours=max_staleness_hours,
        file_checksum_sha256=file_checksum_sha256,
        cleaning_operations=stats["cleaning_operations"],
        reasons=reasons,
    )
    _append_ledger(ledger_path, report)
    return canonical, report


def ingest_demand_csv(
    csv_path: Path,
    dataset_id: str,
    series_id: str,
    source: str,
    timestamp_col: str,
    value_col: str,
    unit: str,
    expected_unit: str = "MW",
    max_staleness_hours: float = 2.0,
    reference_now: pd.Timestamp | None = None,
    allow_negative: bool = False,
    ledger_path: Path | None = None,
) -> tuple[pd.DataFrame | None, IngestionReport]:
    """Read a CSV file safely and run production ingestion validation."""
    ingested_at = datetime.now(timezone.utc).isoformat()
    if not csv_path.exists():
        report = IngestionReport(
            dataset_id=dataset_id,
            series_id=series_id,
            source=source,
            ingestion_timestamp=ingested_at,
            status=IngestionStatus.INGESTION_FAILED.value,
            unit=unit,
            expected_unit=expected_unit,
            frequency="1h",
            timezone="UTC",
            n_rows=0,
            n_finite=0,
            missing_count=0,
            missing_timestamp_count=0,
            duplicate_count=0,
            invalid_count=0,
            latest_timestamp=None,
            data_freshness_hours=None,
            max_staleness_hours=max_staleness_hours,
            file_checksum_sha256=None,
            reasons=[f"File not found: {csv_path}"],
        )
        _append_ledger(ledger_path, report)
        return None, report

    try:
        checksum = compute_file_sha256(csv_path)
        raw_df = pd.read_csv(csv_path)
    except Exception as exc:
        report = IngestionReport(
            dataset_id=dataset_id,
            series_id=series_id,
            source=source,
            ingestion_timestamp=ingested_at,
            status=IngestionStatus.INGESTION_FAILED.value,
            unit=unit,
            expected_unit=expected_unit,
            frequency="1h",
            timezone="UTC",
            n_rows=0,
            n_finite=0,
            missing_count=0,
            missing_timestamp_count=0,
            duplicate_count=0,
            invalid_count=0,
            latest_timestamp=None,
            data_freshness_hours=None,
            max_staleness_hours=max_staleness_hours,
            file_checksum_sha256=None,
            reasons=[f"Malformed or unreadable CSV: {exc}"],
        )
        _append_ledger(ledger_path, report)
        return None, report

    return ingest_demand_dataframe(
        raw_df=raw_df,
        dataset_id=dataset_id,
        series_id=series_id,
        source=source,
        timestamp_col=timestamp_col,
        value_col=value_col,
        unit=unit,
        expected_unit=expected_unit,
        max_staleness_hours=max_staleness_hours,
        reference_now=reference_now,
        allow_negative=allow_negative,
        file_checksum_sha256=checksum,
        ledger_path=ledger_path,
    )


def _append_ledger(ledger_path: Path | None, report: IngestionReport) -> None:
    if ledger_path is None:
        return
    with locked_state_file(ledger_path):
        existing = read_json_list(ledger_path)
        existing.append(report.to_dict())
        atomic_write_json(ledger_path, existing)


def read_ingestion_ledger(ledger_path: Path) -> list[dict[str, Any]]:
    return read_json_list(ledger_path)
