# Data-Center Integration Readiness

## Boundary & Data Honesty
- The existing UCI `ElectricityLoadDiagrams20112014` dataset contains `370` anonymized electricity consumers in Portugal — **not** data-center telemetry.
- No data-center-specific model accuracy claims are made.

## Telemetry Contract (`src/energicore/operations/telemetry_schema.py`)
`FacilityTelemetryRecord` and `validate_telemetry_dataframe` define an extensible schema for future facility integration:
- **Required:** `facility_id`, `timestamp`, and at least one of `total_power_kw` or `energy_kwh`.
- **Optional:** `cooling_power_kw`, `it_load_kw`, `pue` (`>= 1.0`), `rack_power_kw`, `utilization_percentage` (`0`–`100`), `entity_type` (`facility` vs `consumer` vs `system_aggregate`), `metadata`.
