# EnergiCore Phase 8 Architecture

Phase 8 adds a lightweight, file-backed production-operations layer on top of Phases 1–7 (`main` @ `5f4543f`), preserving TimesFM subprocess isolation, all Phase 1–7 APIs, and existing evaluation pipelines.

## Core Modules (`src/energicore/operations/`)
- `ingestion.py`: Canonical ingestion contracts, freshness SLA checks, and auditable ingestion ledger (`INGESTION_SUCCESS`, `INGESTION_PARTIAL`, `INGESTION_STALE`, `INGESTION_REJECTED`, `INGESTION_FAILED`).
- `orchestration.py`: Reproducible forecast run lifecycle (`QUEUED -> RUNNING -> COMPLETED / FAILED / CANCELLED`), duplicate-run concurrency protection, config hashing, and provenance persistence.
- `model_registry.py`: Model version lifecycle (`EXPERIMENTAL -> VALIDATED -> PRODUCTION_CANDIDATE -> ACTIVE / DEPRECATED / DISABLED`) requiring explicit human approval and validation evidence.
- `drift_monitor.py`: Persistent drift event store (`NORMAL`, `WARNING`, `DRIFT_DETECTED`, `CRITICAL`) and realized delayed-actual quality evaluation without future target leakage.
- `fallback_policy.py`: Configurable ordered fallback hierarchy and explicit `SAFE_FAILURE` reporting (never labeled graceful recovery).
- `decision_review.py`: Uncertainty-aware human-in-the-loop review store separating advisory recommendations from operator actions (`ACKNOWLEDGED`, `APPROVED`, `REJECTED`), with zero autonomous grid control.
