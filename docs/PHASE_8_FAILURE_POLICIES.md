# EnergiCore Phase 8 Failure & Fallback Policies

Implemented in `src/energicore/operations/fallback_policy.py` and configured in `configs/operations_production.yaml`.

- **Policy Hierarchy:** Evaluates `primary_model_id` followed by configured `preferred_models` (`lightgbm_direct -> seasonal_naive_24h -> seasonal_naive_168h`).
- **Validation Gate:** Rejects missing artifacts, execution exceptions, shape violations, and non-finite (`NaN`/`Inf`) predictions before any output is returned.
- **Explicit Auditability:** Every fallback records `FallbackEvent` (`original_model`, `fallback_model`, `failure_reason`, `policy_name`, `run_id`, `output_generated`).
- **Safe Failure:** If all candidates fail, returns `status="SAFE_FAILURE"` (`graceful_recovery=False`, `output_generated=False`, HTTP `503` in API) — never silently substituting invalid output or labeling failure as graceful recovery.
