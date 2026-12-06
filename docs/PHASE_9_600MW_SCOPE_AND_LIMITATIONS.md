# EnergiCore Phase 9 — 600 MW Scope & Limitations

## Core Boundary Statement

**The 600 MW reference is an intended target application, NOT an empirically validated facility workload.**

EnergiCore currently contains **no** verified live 600 MW data-center facility dataset.

## Mandatory Engineering & Scientific Rules

1. **No Synthetic-as-Real Misrepresentation:** `SyntheticTelemetryAdapter` (`is_synthetic=True`, `source="synthetic_development_fixture"`) is strictly for development, pipeline verification, and unit testing. It must never be presented as real facility telemetry or real 600 MW validation.
2. **No Extrapolation Claims:** Small consumer aggregates (`UCI LD2011_2014`, ~185–432 MWh/h) and synthetic fixtures cannot be extrapolated into validated hyperscale 600 MW facility accuracy.
3. **Grid Load vs. Facility Demand:** National/regional transmission loads (`opsd_de_load` ~55 GW, `eia930_erco_load` ~50 GW in `MW`) measure aggregate grid demand across millions of customers, not single-facility data-center power (`facility_power_kw` / `MW`) with IT + cooling + PUE dynamics.
4. **Power vs. Energy:** Power (`kW`, `MW`) and energy (`kWh`, `MWh`) are kept strictly distinct across all Phase 9 schemas, validators, and unit checks (`declared_power_unit` required; no silent inference).
5. **Simulated Scenarios:** Any 600 MW scenario analysis must be explicitly labelled `SIMULATED SCENARIO`, document all scaling assumptions, and never be reported as measured model accuracy.
