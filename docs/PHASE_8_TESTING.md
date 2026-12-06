# EnergiCore Phase 8 Testing Strategy

Phase 8 adds 4 dedicated test suites covering positive and negative/failure paths without live network calls:
- `tests/test_production_ingestion.py`: `INGESTION_SUCCESS`, `INGESTION_STALE`, `INGESTION_PARTIAL` (DST, duplicates, missing gaps, negatives/Infs without interpolation), `INGESTION_REJECTED` (unit mismatch, empty), `INGESTION_FAILED` (missing CSV).
- `tests/test_orchestration_and_registry.py`: Run lifecycle (`QUEUED -> RUNNING -> COMPLETED / FAILED / CANCELLED`), `DuplicateRunError`, controlled promotion requiring `approved_by` + `validation_evidence`, automatic deprecation of superseded `ACTIVE` versions.
- `tests/test_drift_fallback_and_decision_review.py`: Drift severity classification (`auto_retrain_triggered=False`), delayed actuals (`target_timestamp <= as_of`), `FALLBACK_APPLIED` vs `SAFE_FAILURE` (`graceful_recovery=False`), invalid forecast rejection in `DecisionReviewStore`, operator actions.
- `tests/test_phase_8_api_and_ci.py`: End-to-end `/ops/*` FastAPI workflows, 400/409/404 validation, bounded Prometheus metrics, and YAML/JSON config validation.
