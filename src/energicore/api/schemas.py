"""Typed Pydantic request/response schemas for Phase 8 operational API endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class IngestionRequest(BaseModel):
    dataset_id: str = Field(..., min_length=1, max_length=64)
    series_id: str = Field(..., min_length=1, max_length=64)
    source: str = Field(default="api_upload", min_length=1, max_length=64)
    unit: str = Field(default="MW", min_length=1, max_length=16)
    expected_unit: str = Field(default="MW", min_length=1, max_length=16)
    max_staleness_hours: float = Field(default=2.0, gt=0.0, le=168.0)
    records: list[dict[str, Any]] = Field(..., min_length=1)


class ForecastRunRequest(BaseModel):
    dataset_id: str = Field(..., min_length=1, max_length=64)
    model_id: str = Field(default="seasonal_naive_24h", min_length=1, max_length=64)
    horizon: int = Field(default=24, ge=1, le=24)
    forecast_origin: str = Field(..., min_length=1, max_length=64)
    trigger_mode: str = Field(default="manual", pattern="^(manual|scheduled)$")
    unit: str = Field(default="MW", min_length=1, max_length=16)
    records: list[dict[str, Any]] = Field(..., min_length=1)


class ModelRegisterRequest(BaseModel):
    model_id: str = Field(..., min_length=1, max_length=64)
    version: str = Field(..., min_length=1, max_length=32)
    model_config_data: dict[str, Any] = Field(default_factory=dict)
    training_dataset: str = Field(..., min_length=1, max_length=64)
    dataset_version: str = Field(..., min_length=1, max_length=64)
    trained_at: str = Field(..., min_length=1, max_length=64)
    validation_metrics: dict[str, Any] = Field(default_factory=dict)


class ModelPromoteRequest(BaseModel):
    model_id: str = Field(..., min_length=1, max_length=64)
    version: str = Field(..., min_length=1, max_length=32)
    target_status: str = Field(
        ...,
        pattern="^(EXPERIMENTAL|VALIDATED|PRODUCTION_CANDIDATE|ACTIVE|DEPRECATED|DISABLED)$",
    )
    approved_by: str | None = Field(default=None, max_length=64)
    validation_evidence: dict[str, Any] | None = None
    notes: str | None = Field(default=None, max_length=500)


class DecisionReviewCreateRequest(BaseModel):
    run_id: str = Field(..., min_length=1, max_length=64)
    dataset_id: str = Field(..., min_length=1, max_length=64)
    model_id: str = Field(..., min_length=1, max_length=64)
    peak_risk_level: str = Field(..., pattern="^(LOW|MODERATE|HIGH|CRITICAL)$")
    calibration_status: str = Field(default="UNAVAILABLE", max_length=32)
    empirical_picp: float | None = Field(default=None, ge=0.0, le=1.0)
    nominal_coverage: float | None = Field(default=None, gt=0.0, lt=1.0)
    forecasts: list[dict[str, Any]] = Field(..., min_length=1)
    extra_warnings: list[str] = Field(default_factory=list)


class OperatorActionRequest(BaseModel):
    operator_id: str = Field(..., min_length=1, max_length=64)
    action: str = Field(..., pattern="^(ACKNOWLEDGED|APPROVED|REJECTED)$")
    notes: str | None = Field(default=None, max_length=500)


class TelemetryValidateRequest(BaseModel):
    facility_id: str = Field(..., min_length=1, max_length=64)
    declared_power_unit: str = Field(..., min_length=1, max_length=16)
    expected_power_unit: str = Field(default="kW", min_length=1, max_length=16)
    source_timezone: str = Field(default="UTC", min_length=1, max_length=64)
    target_frequency: str = Field(default="1h", pattern="^(1min|5min|15min|1h)$")
    mode: str = Field(default="strict", pattern="^(strict|permissive)$")
    records: list[dict[str, Any]] = Field(..., min_length=1, max_length=10000)


class TelemetryForecastRequest(BaseModel):
    facility_id: str = Field(..., min_length=1, max_length=64)
    forecast_origin: str = Field(..., min_length=1, max_length=64)
    horizon: int = Field(default=24, ge=1, le=24)
    model_id: str = Field(default="seasonal_naive_24h", pattern="^(naive|seasonal_naive_24h)$")
    declared_power_unit: str = Field(default="kW", pattern="^(kW)$")
    source_timezone: str = Field(default="UTC", min_length=1, max_length=64)
    records: list[dict[str, Any]] = Field(..., min_length=1, max_length=10000)
