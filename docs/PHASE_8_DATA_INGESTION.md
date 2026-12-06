# EnergiCore Phase 8 Data Ingestion & Quality

Implemented in `src/energicore/operations/ingestion.py` and configured in `configs/operations_production.yaml`.

- **Reuse:** Delegates timestamp normalization, gap exposure, duplicate handling, and schema/unit validation to `energicore.data.external.validation` and SHA-256 hashing to `energicore.data.external.base`.
- **No Silent Interpolation:** Missing hourly intervals and masked invalid/negative demand values remain explicit `NaN`s (`INGESTION_PARTIAL`).
- **Freshness SLA:** Computes `data_freshness_hours` against UTC reference time and flags `INGESTION_STALE` when exceeding `max_staleness_hours` (`2.0h` default).
- **Failure Isolation:** Unit mismatches, empty frames, and missing columns return `INGESTION_REJECTED`; unreadable/missing files return `INGESTION_FAILED`. Every outcome is appended to `data/operations/ingestion_ledger.json`.
