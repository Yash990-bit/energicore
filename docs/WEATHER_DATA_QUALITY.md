# Weather Data Quality & Validation

Implemented in `src/energicore/weather/weather_validation.py` and `src/energicore/weather/weather_cache.py`:
- **Physical Bounds:** Checks all 13 primary variables against `PHYSICAL_BOUNDS` (e.g., `temperature_2m` in `[-60, 60]` °C, `relative_humidity_2m` in `[0, 100]` %, `shortwave_radiation` in `[0, 1500]` W/m²).
- **Structural & Temporal:** Checks null timestamps, duplicate `(location_id, timestamp)` pairs, hourly continuity, and timezone consistency.
- **Caching:** Deterministic SHA-256 cache keys over provider, endpoint, product, coordinates, date range, model, and sorted variables with payload checksum verification.
- **Output:** `reports/weather/weather_data_quality.json` (generated whenever weather data is ingested or processed).
