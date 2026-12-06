# EnergiCore Phase 8 Operational Monitoring & Drift

Implemented in `src/energicore/observability/metrics.py` and `src/energicore/operations/drift_monitor.py`.

- **Bounded-Cardinality Metrics:** Added `energicore_ingestion_events_total`, `energicore_data_freshness_hours`, `energicore_active_forecast_runs`, `energicore_fallback_events_total`, `energicore_drift_events_total`, and `energicore_operator_reviews_total` (no `run_id`, timestamp, or path labels).
- **Drift Events:** Classifies `NORMAL`, `WARNING`, `DRIFT_DETECTED`, and `CRITICAL` with `auto_retrain_triggered: false` and `drift_implies_model_failure: false`.
- **Delayed Actuals:** `evaluate_delayed_actuals` restricts evaluation strictly to `target_timestamp <= as_of`, preventing future target leakage.
- **Grafana:** `monitoring/grafana/dashboards/energicore_overview.json` updated to v2 with 8 panels covering freshness, active runs, ingestion outcomes, and fallback/drift events.
