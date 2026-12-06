# Phase 5 Architecture — Probabilistic Forecasting & Uncertainty Quantification

```text
Phase 2 Forecasts (validation_forecasts.parquet)
   │
   ▼  [uncertainty/calibration.py + conformal.py]
Horizon-Specific Split-Conformal Quantiles (models/metadata/uncertainty/{model}_conformal.json)
   │
   ├──▶ [uncertainty/prediction_intervals.py] Nonnegative intervals [max(0, y_hat - q_h), y_hat + q_h]
   ├──▶ [uncertainty/uncertainty_metrics.py + uncertainty_evaluation.py] PICP, MPIW, NMPIW, Interval Score, Regime slicing
   ├──▶ [uncertainty/risk_assessment.py] Calibration-fitted LOW/MODERATE/HIGH/CRITICAL uncertainty risk
   ├──▶ [operations/intelligence_engine.py] Optional backward-compatible `uncertainty` block
   └──▶ [api/app.py] GET /energy/forecast/uncertainty & GET /energy/uncertainty/metrics
```
