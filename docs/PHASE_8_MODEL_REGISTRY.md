# EnergiCore Phase 8 Model Registry & Versioning

Implemented in `src/energicore/operations/model_registry.py`.

- **Statuses:** `EXPERIMENTAL`, `VALIDATED`, `PRODUCTION_CANDIDATE`, `ACTIVE`, `DEPRECATED`, `DISABLED`.
- **Controlled Promotion:** New registrations start as `EXPERIMENTAL`. Promoting to `PRODUCTION_CANDIDATE` or `ACTIVE` requires non-empty `approved_by` and `validation_evidence`; automatic promotion based solely on historical MAE is rejected.
- **Superseding Active Versions:** Promoting a new version of `model_id` to `ACTIVE` automatically transitions the prior `ACTIVE` version to `DEPRECATED`.
