# Weather Data Sources & Licensing (Open-Meteo)

## 1. Verified Open-Meteo Endpoints
1. **Live Forecast API:** `https://api.open-meteo.com/v1/forecast` — current and upcoming hourly weather forecasts (up to 16 days).
2. **Historical Weather API (Reanalysis):** `https://archive-api.open-meteo.com/v1/archive` — ERA5 (~25 km, 1940–present) and ERA5-Land (~9 km, 1950–present) retrospective atmospheric reanalysis.
3. **Historical Forecast API:** `https://historical-forecast-api.open-meteo.com/v1/forecast` (and `customer-api.open-meteo.com/v1/historical-forecast` for commercial plans) — stitched initial hours of archived NWP model runs, **coverage starting ~2021** (does not overlap 2011–2014).
4. **Previous Runs / Single Runs / Geocoding:** Supported conceptually in the provider abstraction; not required for Phase 3 core tracks.

## 2. Experimental Track Implications
- **Track A (Control):** Phase 2 demand-only models.
- **Track B (Historical Actual-Weather Oracle):** Uses ERA5 reanalysis (`archive-api.open-meteo.com`) when a location is configured; explicitly labeled retrospective oracle, **never** presented as an operational forecast.
- **Track C (Operational Weather Forecast Vintage):** Blocked for `2011–2014` because Open-Meteo's archived forecast runs begin ~2021. Pipeline and vintage-leakage guards (`weather_available_at <= electricity_forecast_origin`) are implemented and verified on synthetic fixtures.
- **Track D (Live Forecast Integration):** Inference-ready live weather retrieval and alignment pipeline with automatic demand-only fallback when location or API is unavailable.

## 3. Licensing & Attribution
- **Non-Commercial / Research:** Creative Commons Attribution 4.0 (**CC BY 4.0**), capped at **10,000 API calls/day**.
- **Required Attribution:** *"Weather data by Open-Meteo.com"* with link to `https://open-meteo.com/`.
- **Commercial Use:** Requires a paid Open-Meteo subscription (`https://open-meteo.com/en/pricing`).
