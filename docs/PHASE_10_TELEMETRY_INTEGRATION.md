# EnergiCore Phase 10 — Telemetry Integration & Data Quality

## 1. Adapter Architecture

- **Base Contract (`src/energicore/telemetry/adapters/base.py`):** `TelemetrySourceAdapter`, `TelemetryMappingConfig` (configurable `column_mapping` + `power_unit_scale`), `apply_telemetry_mapping`, and `TelemetrySourceUnavailableError`.
- **Implemented Adapters:**
  - `SyntheticTelemetryAdapter` (Phase 9, preserved unchanged; `is_synthetic=True`).
  - `CSVTelemetryAdapter` (Phase 9, extended with optional `TelemetryMappingConfig`; `is_synthetic=False`, 100 MB limit, SHA-256 checksum).
  - `HTTPTelemetryAdapter` (Phase 10, `src/energicore/telemetry/adapters/http_adapter.py`): `requests.Session` REST/JSON ingestion with configurable timeout, bounded exponential-backoff retries on transient 5xx/transport errors (never retrying 4xx), optional `Authorization`/`X-API-Key` header, configurable `start_time`/`end_time` query params, `max_records` guard, and SHA-256 payload checksum.
- **Future Work:** Direct SQL/TSDB or facility BMS/Modbus/MQTT connectors are not implemented and remain out of scope until real facility infrastructure is provisioned.

## 2. Idempotent Batch Ingestion & Quality Classification

`src/energicore/telemetry/ingestion_reliability.py` provides `TelemetryIngestionStore` (backed by atomic JSON + `flock` in `state_store.py`) and `BatchIngestionSummary`:

- Tracks `(batch_id, payload_sha256)` so repeated ingestion of an identical batch returns `is_idempotent_replay=True` with `skipped_records = total_records` and `accepted_records = 0`.
- Classifies `accepted_records`, `rejected_records`, `skipped_records`, `duplicate_records`, and `delayed_records` (based on `collection_timestamp - timestamp > max_staleness_hours`).
- Computes `data_freshness_hours` relative to UTC reference time.

## 3. Provenance & 600 MW Boundary

All adapters and ingestion summaries carry explicit `is_synthetic`, `source_id`/`source_identifier`, `source_type`, `schema_version`, and `ingestion_timestamp`. No real 600 MW facility data is connected or validated.
