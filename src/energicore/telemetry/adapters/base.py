"""Base telemetry adapter contracts, configurable mappings, and source errors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from energicore.telemetry.schemas import TelemetryIngestionReport, TelemetryQualityReport


class TelemetrySourceUnavailableError(RuntimeError):
    """Raised when an external telemetry source cannot be reached or returns 5xx/invalid transport."""


@dataclass(frozen=True)
class TelemetryMappingConfig:
    """Configurable column and unit mapping for heterogeneous facility telemetry sources."""

    source_id: str
    source_type: str = "external"
    is_synthetic: bool = False
    column_mapping: dict[str, str] = field(default_factory=dict)
    power_columns: tuple[str, ...] = ("facility_power_kw", "it_power_kw", "cooling_power_kw")
    power_unit_scale: float = 1.0


def apply_telemetry_mapping(raw_df: pd.DataFrame, mapping: TelemetryMappingConfig | None) -> pd.DataFrame:
    """Apply configured column renames and power scaling without mutating the caller's DataFrame."""
    work = raw_df.copy()
    if mapping is None:
        return work
    if mapping.column_mapping:
        work = work.rename(columns=mapping.column_mapping)
    if mapping.power_unit_scale != 1.0:
        for col in mapping.power_columns:
            if col in work.columns:
                work[col] = pd.to_numeric(work[col], errors="coerce") * float(mapping.power_unit_scale)
    return work


class TelemetrySourceAdapter(ABC):
    """Abstract base contract for facility telemetry ingestion adapters."""

    source_id: str
    source_type: str
    is_synthetic: bool

    @abstractmethod
    def ingest(self, **kwargs: Any) -> tuple[pd.DataFrame, TelemetryIngestionReport, TelemetryQualityReport]:
        """Fetch, validate, and align telemetry into the canonical UTC schema."""
