# Weather Feature Engineering

Implemented in `src/energicore/features/weather_features.py` and `src/energicore/features/energy_weather_features.py`:
- **Core Weather (`wx_*`):** `temperature_2m`, `relative_humidity_2m`, `apparent_temperature`, `dew_point_2m`, `precipitation`, `cloud_cover`, `wind_speed_10m`, `shortwave_radiation`.
- **Temporal Dynamics:** `wx_temp_diff_{1,3,6}h`, `wx_temp_roll_{mean,min,max,range}_24h`, `wx_humidity_roll_mean_24h`, `wx_is_rain`, `wx_precip_roll_sum_24h`, `wx_solar_roll_mean_24h`.
- **Energy-Specific (`ewx_*`):**
  - Cooling Degree Hours: `ewx_cdh = max(temp - cooling_base_c, 0)` (default `22.0` °C) + cumulative `{6,12,24}h` sums.
  - Heating Degree Hours: `ewx_hdh = max(heating_base_c - temp, 0)` (default `18.0` °C) + cumulative `{6,12,24}h` sums.
  - Interactions: `temp_x_hour`, `cdh_x_hour`, `hdh_x_hour`, `temp_x_weekend`, `apparent_x_humidity`.
  - Climatology Anomaly: `(month, hour)` mean temperature fitted strictly on training weather (`fit_temperature_climatology`).
