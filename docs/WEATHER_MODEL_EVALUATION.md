# Weather Model Evaluation & Phase 3 Status

- **Track A (Control):** Phase 2 results preserved intact (`timesfm_2p5_200m` Test MAE `7,540.68 kWh`, `WAPE 3.14%`; `lightgbm_direct` Test MAE `7,922.17 kWh`, `RMSE 11,405.70 kWh`, `WAPE 3.29%`).
- **Track B (Oracle) & Track C (Forecast-Vintage) on UCI 2011–2014:** **BLOCKED** — UCI consumer coordinates are undisclosed (`latitude: null`), and Open-Meteo Historical Forecast API (~2021+) does not overlap 2011–2014. No fabricated weather metrics are reported.
- **Synthetic End-to-End Verification:** Verified `WeatherAwareLightGBMForecaster` training, persistence, vintage-leakage rejection, peak/regime evaluation, and demand-only fallback on synthetic fixtures in `tests/test_weather_lightgbm_and_inference.py`.
