"""Extensible energy observation and future data-center telemetry schema & validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FacilityTelemetryRecord:
    """Optional future data-center / facility telemetry contract.

    Note: The existing UCI ElectricityLoadDiagrams20112014 dataset contains anonymized
    consumer series, not data-center telemetry. This schema defines the future integration
    boundary without fabricating data-center measurements.
    """

    facility_id: str
    timestamp: pd.Timestamp
    entity_type: str = "facility"  # 'facility' vs 'consumer'
    total_power_kw: float | None = None
    energy_kwh: float | None = None
    cooling_power_kw: float | None = None
    it_load_kw: float | None = None
    pue: float | None = None
    rack_power_kw: float | None = None
    utilization_percentage: float | None = None
    unit_system: str = "metric_kw_kwh"
    metadata: dict[str, Any] | None = None

    def validate(self) -> None:
        """Validate physical consistency, non-negativity, and PUE/utilization bounds."""
        if not self.facility_id or not str(self.facility_id).strip():
            raise ValueError("facility_id must be a non-empty string.")
        if self.entity_type not in {"facility", "consumer", "system_aggregate"}:
            raise ValueError(f"Unsupported entity_type: {self.entity_type!r}")
        if pd.isna(pd.to_datetime(self.timestamp, errors="coerce")):
            raise ValueError(f"Invalid timestamp: {self.timestamp!r}")
        if self.total_power_kw is None and self.energy_kwh is None:
            raise ValueError("At least one of total_power_kw or energy_kwh must be provided.")

        for name, val in [
            ("total_power_kw", self.total_power_kw),
            ("energy_kwh", self.energy_kwh),
            ("cooling_power_kw", self.cooling_power_kw),
            ("it_load_kw", self.it_load_kw),
            ("rack_power_kw", self.rack_power_kw),
        ]:
            if val is not None:
                if not np.isfinite(val) or val < 0.0:
                    raise ValueError(f"{name} must be finite and non-negative, got {val}.")

        if self.pue is not None:
            if not np.isfinite(self.pue) or self.pue < 1.0:
                raise ValueError(f"PUE must be >= 1.0, got {self.pue}.")

        if self.utilization_percentage is not None:
            if not (0.0 <= self.utilization_percentage <= 100.0):
                raise ValueError(
                    f"utilization_percentage must be in [0, 100], got {self.utilization_percentage}."
                )


def validate_telemetry_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Validate a batch DataFrame of facility/energy telemetry observations."""
    required = {"facility_id", "timestamp"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Telemetry DataFrame missing required columns: {sorted(missing)}")
    if "total_power_kw" not in df.columns and "energy_kwh" not in df.columns:
        raise ValueError("Telemetry DataFrame must contain 'total_power_kw' or 'energy_kwh'.")

    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    if ts.isna().any():
        raise ValueError(f"Found {int(ts.isna().sum())} invalid timestamps in telemetry.")

    if "pue" in df.columns:
        pue = df["pue"].dropna()
        if (pue < 1.0).any():
            raise ValueError("Telemetry contains PUE < 1.0.")

    if "utilization_percentage" in df.columns:
        util = df["utilization_percentage"].dropna()
        if ((util < 0.0) | (util > 100.0)).any():
            raise ValueError("Telemetry contains utilization_percentage outside [0, 100].")

    return {
        "valid": True,
        "rows": int(len(df)),
        "facilities": int(df["facility_id"].nunique()),
        "datetime_min": ts.min().isoformat() if not df.empty else None,
        "datetime_max": ts.max().isoformat() if not df.empty else None,
    }
