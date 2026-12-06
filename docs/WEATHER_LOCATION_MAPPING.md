# Weather Location Mapping & Geographic Provenance

## 1. Dataset Geography Investigation
- **Dataset:** UCI `ElectricityLoadDiagrams20112014` (donated by Artur Trindade, 2015).
- **Verified Country:** **Portugal** (consistent with Portuguese utility/industrial metering context and `Europe/Lisbon` local-time documentation).
- **City / Substation Coordinates:** **Undisclosed.** Neither the UCI repository metadata nor the original dataset documentation provides latitude, longitude, elevation, or city-level mapping for the 370 anonymized consumers (`MT_001`–`MT_370`).

## 2. Spatial Representativeness Limitations
- Consumers may be geographically dispersed across Portugal (coastal vs. inland, northern vs. southern climate zones).
- Even if a single city (e.g., Lisbon or Porto) were selected as a proxy, single-point weather cannot fully represent nationwide or multi-region load aggregation.

## 3. Configuration Policy
- Per Phase 3 safety rules, `configs/weather_config.yaml` keeps `latitude: null`, `longitude: null`, `timezone: null`, `elevation_m: null`, and `confidence: "unknown"`.
- **No arbitrary city weather is downloaded silently.**
- All provider, validation, alignment, feature, modeling, and inference modules are implemented and tested against documented synthetic fixtures.
- If a user-approved proxy location (e.g., Lisbon `38.7223, -9.1393`) is configured later, any resulting experiments must be explicitly labeled **Proxy-Location Experiments**, not verified system-weather experiments.
