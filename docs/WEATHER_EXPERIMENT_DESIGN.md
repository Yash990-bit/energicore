# Weather Experiment Design & Backtesting Methodology

## Four Separated Experimental Tracks
1. **Track A — Demand-Only Control:** Preserved Phase 2 models (`50b71f9`).
2. **Track B — Historical Actual-Weather Oracle (`lightgbm_weather_oracle`):** Uses ERA5 reanalysis at target timestamps; strictly retrospective association only. Currently **blocked** because UCI consumer coordinates are undisclosed (`latitude: null`).
3. **Track C — Operational Forecast-Vintage (`lightgbm_weather_forecast`):** Requires `weather_available_at <= electricity_forecast_origin` (`validate_forecast_vintage_availability`). Currently **blocked** because Open-Meteo Historical Forecast API (~2021+) does not overlap UCI 2011–2014.
4. **Track D — Live Forecast Integration:** Implemented in `weather_prediction.py` (`generate_weather_aware_forecast`) with automatic fallback to Phase 2 demand-only models (`fallback_used=True`, `experiment_type='demand_only_fallback'`) when coordinates or API are unavailable.

## TimesFM 2.5 Conditioning Investigation
Inspected installed `timesfm==3.0.2`: `TimesFM_2p5_200M_torch.forecast(self, horizon: int, inputs: list[numpy.ndarray])` accepts univariate target arrays only and does not expose native external weather covariate conditioning.
