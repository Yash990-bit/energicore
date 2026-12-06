# Phase 3 Architecture & Inference Flow

```text
configs/weather_config.yaml (location validated; null coords blocked)
   │
   ▼  [weather/] open_meteo_client.py + weather_cache.py + response_parser.py + weather_validation.py
Canonical Processed Weather Parquet + reports/weather/weather_data_quality.json
   │
   ▼  [features/] weather_features.py + energy_weather_features.py
Causal Weather + CDH/HDH + Training-Fitted Climatology Features
   │
   ▼  [forecasting/] weather_lightgbm.py + weather_prediction.py
24h Weather-Aware Forecast (or Explicit Demand-Only Fallback if Weather/Location Unavailable)
```

## CLI Entrypoints
- `scripts/download_weather_data.py --product {historical,historical-forecast,live-forecast}`
- `scripts/process_weather_data.py`
- `scripts/run_weather_experiments.py --experiment {oracle,forecast-vintage}`
- `scripts/evaluate_weather_models.py`
- `scripts/generate_weather_aware_forecast.py --horizon 24`
