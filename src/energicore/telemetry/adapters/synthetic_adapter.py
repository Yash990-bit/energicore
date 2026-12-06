"""Explicitly labelled synthetic data-center telemetry adapter for dev & testing only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energicore.telemetry.schemas import (
    TELEMETRY_SCHEMA_VERSION,
    TelemetryIngestionReport,
    TelemetryQualityReport,
)
from energicore.telemetry.timestamp_alignment import align_telemetry_timestamps


class SyntheticTelemetryAdapter:
    """Generates deterministic, explicitly-labelled synthetic facility telemetry.

    WARNING: Outputs are strictly synthetic (`is_synthetic=True`) and must NEVER
    be presented as real data-center facility measurements.
    """

    def generate(
        self,
        facility_id: str = "SYNTHETIC_DC_DEV",
        start: str = "2025-01-01T00:00:00Z",
        periods: int = 720,
        frequency: str = "1h",
        base_it_kw: float = 2000.0,
        seed: int = 42,
    ) -> tuple[pd.DataFrame, TelemetryIngestionReport, TelemetryQualityReport]:
        rng = np.random.default_rng(seed)
        ts = pd.date_range(start=start, periods=periods, freq=frequency)
        hours = np.arange(periods, dtype=np.float64)

        # Diurnal + workload regime variation (low/medium/high/GPU burst)
        diurnal = 0.15 * np.sin(2.0 * np.pi * (hours % 24.0) / 24.0)
        cpu_util = np.clip(45.0 + 25.0 * diurnal + rng.normal(0.0, 5.0, periods), 5.0, 98.0)
        gpu_util = np.clip(35.0 + 30.0 * np.sin(2.0 * np.pi * hours / 72.0) + rng.normal(0.0, 6.0, periods), 0.0, 99.0)
        active_jobs = np.maximum(0, np.round(20.0 + 0.6 * cpu_util + 0.8 * gpu_util + rng.normal(0.0, 4.0, periods))).astype(int)

        it_power_kw = base_it_kw * (0.55 + 0.003 * cpu_util + 0.004 * gpu_util)
        ambient_temp_c = 20.0 + 6.0 * np.sin(2.0 * np.pi * (hours % 24.0) / 24.0) + rng.normal(0.0, 0.8, periods)
        humidity_percent = np.clip(45.0 + 10.0 * np.cos(2.0 * np.pi * (hours % 24.0) / 24.0), 15.0, 85.0)

        # Dynamic PUE driven by ambient temperature & cooling load (never constant)
        pue = np.maximum(1.05, 1.18 + 0.012 * np.maximum(0.0, ambient_temp_c - 18.0) + rng.normal(0.0, 0.01, periods))
        facility_power_kw = it_power_kw * pue
        cooling_power_kw = facility_power_kw - it_power_kw

        raw_df = pd.DataFrame(
            {
                "timestamp": ts,
                "facility_id": facility_id,
                "source": "synthetic_development_fixture",
                "cpu_utilization": np.round(cpu_util, 2),
                "gpu_utilization": np.round(gpu_util, 2),
                "active_jobs": active_jobs,
                "it_power_kw": np.round(it_power_kw, 3),
                "ambient_temperature_c": np.round(ambient_temp_c, 2),
                "humidity_percent": np.round(humidity_percent, 2),
                "cooling_power_kw": np.round(cooling_power_kw, 3),
                "facility_power_kw": np.round(facility_power_kw, 3),
                "pue": np.round(pue, 4),
            }
        )

        aligned, q_report = align_telemetry_timestamps(
            raw_df,
            facility_id=facility_id,
            timestamp_col="timestamp",
            source_timezone="UTC",
            target_frequency=frequency,
        )

        ing_report = TelemetryIngestionReport(
            source_identifier="synthetic_development_fixture",
            schema_version=TELEMETRY_SCHEMA_VERSION,
            validation_mode="strict",
            record_count=periods,
            accepted_record_count=periods,
            rejected_record_count=0,
            missing_interval_count=q_report.n_missing_intervals,
            duplicate_count=q_report.duplicate_timestamps_resolved,
            timestamp_start=str(aligned["timestamp"].min()),
            timestamp_end=str(aligned["timestamp"].max()),
            unit_metadata={"power": "kW", "temperature": "C", "humidity": "%"},
            timezone_assumption="UTC -> UTC",
            is_synthetic=True,
            validation_warnings=["SYNTHETIC_FIXTURE: Not real facility telemetry."],
        )
        return aligned, ing_report, q_report
