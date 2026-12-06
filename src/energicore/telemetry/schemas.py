"""Versioned Phase 9 data-center telemetry schemas and report contracts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

TELEMETRY_SCHEMA_VERSION = "1.0.0"
SUPPORTED_FREQUENCIES = ("1min", "5min", "15min", "1h")
SUPPORTED_POWER_UNITS = ("kW", "MW")


def _check_finite_nonneg(v: float | None, name: str) -> float | None:
    if v is None:
        return None
    import math

    if not math.isfinite(v) or v < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {v!r}.")
    return v


class ITTelemetry(BaseModel):
    schema_version: str = Field(default=TELEMETRY_SCHEMA_VERSION)
    timestamp: str
    collection_timestamp: str | None = None
    facility_id: str = Field(..., min_length=1, max_length=64)
    source: str = Field(..., min_length=1, max_length=64)
    source_timezone: str = Field(default="UTC", min_length=1, max_length=64)
    cpu_utilization: float | None = Field(default=None, ge=0.0, le=100.0)
    gpu_utilization: float | None = Field(default=None, ge=0.0, le=100.0)
    active_jobs: int | None = Field(default=None, ge=0)
    it_power_kw: float
    power_unit: Literal["kW"] = "kW"

    @field_validator("it_power_kw")
    @classmethod
    def _val_power(cls, v: float) -> float:
        res = _check_finite_nonneg(v, "it_power_kw")
        assert res is not None
        return res


class CoolingTelemetry(BaseModel):
    schema_version: str = Field(default=TELEMETRY_SCHEMA_VERSION)
    timestamp: str
    collection_timestamp: str | None = None
    facility_id: str = Field(..., min_length=1, max_length=64)
    source: str = Field(..., min_length=1, max_length=64)
    source_timezone: str = Field(default="UTC", min_length=1, max_length=64)
    ambient_temperature_c: float | None = Field(default=None, ge=-60.0, le=70.0)
    humidity_percent: float | None = Field(default=None, ge=0.0, le=100.0)
    cooling_power_kw: float
    power_unit: Literal["kW"] = "kW"

    @field_validator("cooling_power_kw")
    @classmethod
    def _val_cooling(cls, v: float) -> float:
        res = _check_finite_nonneg(v, "cooling_power_kw")
        assert res is not None
        return res


class FacilityTelemetry(BaseModel):
    schema_version: str = Field(default=TELEMETRY_SCHEMA_VERSION)
    timestamp: str
    collection_timestamp: str | None = None
    facility_id: str = Field(..., min_length=1, max_length=64)
    source: str = Field(..., min_length=1, max_length=64)
    source_timezone: str = Field(default="UTC", min_length=1, max_length=64)
    facility_power_kw: float
    pue: float | None = Field(default=None, ge=1.0, le=10.0)
    power_unit: Literal["kW"] = "kW"

    @field_validator("facility_power_kw")
    @classmethod
    def _val_fac(cls, v: float) -> float:
        res = _check_finite_nonneg(v, "facility_power_kw")
        assert res is not None
        return res


class GridContextTelemetry(BaseModel):
    schema_version: str = Field(default=TELEMETRY_SCHEMA_VERSION)
    timestamp: str
    region: str = Field(..., min_length=1, max_length=64)
    source: str = Field(..., min_length=1, max_length=64)
    source_timezone: str = Field(default="UTC", min_length=1, max_length=64)
    grid_load_mw: float
    load_unit: Literal["MW"] = "MW"
    electricity_price: float | None = None

    @field_validator("grid_load_mw")
    @classmethod
    def _val_grid(cls, v: float) -> float:
        res = _check_finite_nonneg(v, "grid_load_mw")
        assert res is not None
        return res


@dataclass(frozen=True)
class TelemetryIngestionReport:
    source_identifier: str
    schema_version: str
    validation_mode: str
    record_count: int
    accepted_record_count: int
    rejected_record_count: int
    missing_interval_count: int
    duplicate_count: int
    timestamp_start: str | None
    timestamp_end: str | None
    unit_metadata: dict[str, str]
    timezone_assumption: str
    is_synthetic: bool
    file_checksum_sha256: str | None = None
    validation_warnings: list[str] = field(default_factory=list)
    validation_errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TelemetryQualityReport:
    facility_id: str
    target_frequency: str
    source_timezone: str
    canonical_timezone: str
    n_expected_intervals: int
    n_observed_intervals: int
    n_missing_intervals: int
    completeness_pct: float
    duplicate_timestamps_resolved: int
    out_of_order_input: bool
    non_finite_count: int
    imputation_applied: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
