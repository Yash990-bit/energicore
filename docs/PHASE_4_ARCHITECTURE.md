# Phase 4 Architecture — Energy Operations Intelligence

```text
Phase 2 Forecasts + Phase 1 Demand History + Phase 3 Weather/Fallback
   │
   ├── [operations/peak_load.py] 24h peak magnitude, timestamp, risk (LOW..CRITICAL)
   ├── [operations/anomaly_detection.py] Causal Rolling MAD, Residual MAD, IsolationForest
   ├── [operations/forecast_deviation.py] Horizon/Hour/DOW error & systematic bias
   ├── [operations/alert_engine.py] Explainable alerts + cooldown deduplication + lifecycle
   ├── [operations/telemetry_schema.py] Optional future data-center telemetry contract
   │
   ▼  [operations/intelligence_engine.py]
Unified Energy Intelligence Report
   │
   ▼  [api/app.py]
FastAPI REST Endpoints (/health, /energy/{forecast,peak,anomalies,alerts,intelligence,metrics})
```
