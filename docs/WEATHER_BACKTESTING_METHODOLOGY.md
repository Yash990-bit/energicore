# Weather Backtesting & Inference Architecture

- Operational weather-aware models enforce `validate_forecast_vintage_availability(weather_available_at, electricity_forecast_origin)` and reject `historical_reanalysis` inputs via `Leakage guard`.
- Evaluation (`src/energicore/evaluation/weather_evaluation.py`) supports peak-demand metrics (`evaluate_peak_demand`), temperature-regime slicing (`evaluate_by_weather_regime`), and paired per-origin comparisons (`compare_weather_vs_control`).
- When live weather or location configuration is unavailable, `generate_weather_aware_forecast` falls back cleanly to Phase 2 `lightgbm_direct` (`fallback_used=True`, `weather_feature_availability='unavailable'`).
