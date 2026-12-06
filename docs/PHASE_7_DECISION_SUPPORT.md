# EnergiCore Phase 7 Decision-Support Evaluation

## Scope & Oversight Boundary

EnergiCore is strictly a **decision-support platform**. It emits advisory recommendations and does **not** issue autonomous grid-control commands, trading orders, or dispatch actions.

Because live human-operator evaluation is not available in this environment, Phase 7 labels its evaluation explicitly as `deterministic_decision_support_simulation` (`human_operator_validation: false`).

## Deterministic Scenarios (Scenarios A–E)

Implemented in `src/energicore/evaluation/decision_support.py`:
- **Scenario A — Upcoming Demand Peak:** Verifies peak threshold classification (`CRITICAL`), lead-time horizon (`+14h`), interval width communication, and advisory review prompt.
- **Scenario B — High Uncertainty:** Flags `WARNING` when empirical `PICP` deviates from nominal coverage by `>= 0.10` and identifies affected horizons without claiming guaranteed 90% coverage.
- **Scenario C — Data Drift:** Distinguishes `DRIFT_DETECTED` (`PSI >= 0.25`) from `model_monitoring_status = "HEALTHY"` so operators investigate feature shifts without falsely assuming model failure.
- **Scenario D — Missing or Delayed Data:** Surfaces `DEGRADED_INPUT` with explicit missing-hour counts and active safe fallback provenance.
- **Scenario E — Extreme Demand Event:** Escalates `CRITICAL` peak risk alongside explicit historical extreme-regime under-coverage caveats.

## Per-Dimension Evaluation

Evaluated transparently across 9 independent dimensions (`forecast_usefulness`, `peak_awareness`, `uncertainty_communication`, `drift_awareness`, `data_quality`, `alert_quality`, `explainability`, `reliability`, `reproducibility`) without hiding individual failures inside an opaque composite score.
