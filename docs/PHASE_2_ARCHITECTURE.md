# Phase 2 Architecture

Phase 2 extends `src/energicore/` cleanly without modifying Phase 1 modules:

```text
data/processed/hourly_aggregate_total.parquet + split_metadata.json
   │
   ▼  [features/] calendar_features.py, lag_features.py, rolling_features.py, feature_pipeline.py
Causal Origin Features (<= t) + Future-Known Target Calendar (t + h)
   │
   ▼  [forecasting/]
   ├── naive.py, seasonal_naive.py (24h, 168h), moving_average.py (6h, 12h, 24h, 168h)
   ├── lightgbm_model.py (Direct 24-horizon LGBMRegressor ensemble)
   └── timesfm_model.py (Isolated TimesFM 2.5 200M PyTorch zero-shot adapter)
   │
   ▼  [evaluation/] metrics.py, backtesting.py, model_comparison.py, evaluation_reports.py
Rolling-Origin Backtesting (Validation -> Model Selection -> Refit -> Test)
   │
   ├── models/trained/lightgbm/ & models/metadata/{model_registry.json, feature_schema.json}
   ├── data/predictions/{validation_forecasts.parquet, test_forecasts.parquet}
   └── reports/model_comparison/{model_comparison.csv, model_comparison.json, horizon_metrics.csv}
```

## CLI Entrypoints
- `scripts/run_forecasting.py --models {baseline,lightgbm,timesfm,all}`
- `scripts/evaluate_models.py`
- `scripts/generate_forecast.py --horizon 24`
