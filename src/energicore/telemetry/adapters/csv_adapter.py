"""Safe CSV telemetry adapter with file-size limits, SHA-256 provenance, and alignment."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from energicore.data.external.base import compute_file_sha256
from energicore.telemetry.adapters.base import TelemetryMappingConfig, apply_telemetry_mapping
from energicore.telemetry.schemas import (
    TELEMETRY_SCHEMA_VERSION,
    TelemetryIngestionReport,
    TelemetryQualityReport,
)
from energicore.telemetry.timestamp_alignment import align_telemetry_timestamps
from energicore.telemetry.validators import validate_telemetry_dataframe


class CSVTelemetryAdapter:
    """Ingest facility telemetry CSVs with explicit unit, timezone, and schema validation."""

    def __init__(self, max_file_mb: float = 100.0) -> None:
        self.max_file_bytes = int(max_file_mb * 1024 * 1024)

    def ingest_csv(
        self,
        csv_path: Path,
        facility_id: str,
        declared_power_unit: str,
        expected_power_unit: str = "kW",
        source_timezone: str = "UTC",
        target_frequency: str = "1h",
        mode: str = "strict",
        required_columns: tuple[str, ...] = ("timestamp", "facility_id", "facility_power_kw"),
        mapping: TelemetryMappingConfig | None = None,
    ) -> tuple[pd.DataFrame, TelemetryIngestionReport, TelemetryQualityReport]:
        resolved = csv_path.resolve()
        if not resolved.exists() or not resolved.is_file():
            raise FileNotFoundError(f"Telemetry CSV not found: {csv_path}")
        if resolved.stat().st_size > self.max_file_bytes:
            raise ValueError(f"Telemetry CSV exceeds max_file_bytes ({self.max_file_bytes}).")

        checksum = compute_file_sha256(resolved)
        raw_df = apply_telemetry_mapping(pd.read_csv(resolved), mapping)
        total_rows = int(len(raw_df))

        accepted, rejected, warnings, errors = validate_telemetry_dataframe(
            raw_df,
            required_columns=required_columns,
            expected_power_unit=expected_power_unit,
            declared_power_unit=declared_power_unit,
            mode=mode,
        )
        if accepted.empty:
            raise ValueError("No valid telemetry records remained after validation.")

        aligned, q_report = align_telemetry_timestamps(
            accepted,
            facility_id=facility_id,
            timestamp_col="timestamp",
            source_timezone=source_timezone,
            target_frequency=target_frequency,
        )

        ing_report = TelemetryIngestionReport(
            source_identifier=resolved.name,
            schema_version=TELEMETRY_SCHEMA_VERSION,
            validation_mode=mode,
            record_count=total_rows,
            accepted_record_count=int(len(accepted)),
            rejected_record_count=int(len(rejected)),
            missing_interval_count=q_report.n_missing_intervals,
            duplicate_count=q_report.duplicate_timestamps_resolved,
            timestamp_start=str(aligned["timestamp"].min()),
            timestamp_end=str(aligned["timestamp"].max()),
            unit_metadata={"power": expected_power_unit},
            timezone_assumption=f"{source_timezone} -> UTC",
            is_synthetic=False,
            file_checksum_sha256=checksum,
            validation_warnings=warnings,
            validation_errors=errors,
        )
        return aligned, ing_report, q_report
