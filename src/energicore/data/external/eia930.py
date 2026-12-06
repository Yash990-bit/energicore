"""U.S. EIA-930 Hourly Electric Grid Monitor dataset adapter."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import pandas as pd

from energicore.data.external.base import (
    BaseExternalAdapter,
    DatasetManifest,
    compute_file_sha256,
)
from energicore.data.external.validation import (
    normalize_hourly_series,
    validate_canonical_dataset,
)


class EIA930Adapter(BaseExternalAdapter):
    """Adapter for EIA-930 six-month balance CSV files."""

    def acquire(self, raw_dir: Path, force: bool = False) -> list[Path]:
        sub_dir = raw_dir / str(self.config.get("local_dir", "eia930"))
        sub_dir.mkdir(parents=True, exist_ok=True)
        urls: list[str] = [str(u) for u in self.config.get("source_urls", [])]
        paths: list[Path] = []
        for url in urls:
            fname = url.rsplit("/", 1)[-1]
            dest = sub_dir / fname
            if not dest.exists() or force:
                req = Request(url, headers={"User-Agent": "EnergiCore-Phase7/1.0"})
                with urlopen(req, timeout=120) as resp, dest.open("wb") as out:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
            paths.append(dest)
        return paths

    def load_canonical(
        self,
        raw_paths: list[Path],
    ) -> tuple[pd.DataFrame, DatasetManifest]:
        if not raw_paths:
            raise ValueError("EIA930Adapter requires at least one raw CSV path.")

        frames: list[pd.DataFrame] = []
        file_hashes: dict[str, str] = {}
        hour_25_count = 0
        required_cols = {"Balancing Authority", "UTC Time at End of Hour", "Demand (MW)"}

        for p in raw_paths:
            if not p.exists():
                raise FileNotFoundError(f"EIA-930 CSV not found: {p}")
            file_hashes[p.name] = compute_file_sha256(p)
            df_part = pd.read_csv(
                p,
                usecols=lambda c: c in required_cols or c == "Hour Number",
                low_memory=False,
            )
            missing = required_cols - set(df_part.columns)
            if missing:
                raise ValueError(f"EIA-930 file {p.name} missing columns: {sorted(missing)}")
            sub = df_part[df_part["Balancing Authority"] == self.series_id].copy()
            if "Hour Number" in sub.columns:
                hour_25_count += int((pd.to_numeric(sub["Hour Number"], errors="coerce") == 25).sum())
            frames.append(sub)

        combined = pd.concat(frames, ignore_index=True)
        if combined.empty:
            raise ValueError(f"No rows found for Balancing Authority {self.series_id!r}.")

        # Handle comma-formatted numbers in Demand (MW) if present
        if combined["Demand (MW)"].dtype == object:
            combined["Demand (MW)"] = combined["Demand (MW)"].astype(str).str.replace(",", "", regex=False)

        canonical, stats = normalize_hourly_series(
            combined,
            timestamp_col="UTC Time at End of Hour",
            value_col="Demand (MW)",
            series_id=self.series_id,
            unit=str(self.config.get("unit", "MW")),
            source=self.dataset_id,
            allow_negative=bool(self.config.get("allow_negative", False)),
        )
        validate_canonical_dataset(
            canonical,
            expected_frequency=str(self.config.get("frequency", "1h")),
            expected_unit=str(self.config.get("unit", "MW")),
            allow_negative=bool(self.config.get("allow_negative", False)),
        )

        combined_hash = hashlib.sha256(
            "|".join(f"{k}:{v}" for k, v in sorted(file_hashes.items())).encode("utf-8")
        ).hexdigest()

        urls = [str(u) for u in self.config.get("source_urls", [])]
        manifest = DatasetManifest(
            dataset_id=self.dataset_id,
            series_id=self.series_id,
            source_url="; ".join(urls),
            publisher=str(self.config.get("publisher", "U.S. Energy Information Administration (EIA)")),
            license=str(self.config.get("license", "U.S. Government Work (Public Domain)")),
            download_timestamp=datetime.now(timezone.utc).isoformat(),
            observation_start=str(canonical["timestamp"].min()),
            observation_end=str(canonical["timestamp"].max()),
            sampling_frequency=str(self.config.get("frequency", "1h")),
            measurement_unit=str(self.config.get("unit", "MW")),
            timezone="UTC (hour-ending)",
            aggregation_level=str(self.config.get("aggregation_level", "balancing_authority_grid")),
            geography=str(self.config.get("geography", "")),
            n_observations=stats["n_observations"],
            n_finite_observations=stats["n_finite_observations"],
            missing_value_count=stats["missing_value_count"],
            missing_timestamp_count=stats["missing_timestamp_count"],
            duplicate_count=stats["duplicate_count"],
            invalid_value_count=stats["invalid_value_count"],
            cleaning_operations=stats["cleaning_operations"],
            checksum_sha256=combined_hash,
            notes={
                "local_timezone_reference": str(self.config.get("local_timezone_reference", "America/Chicago")),
                "hour_ending_convention": True,
                "dst_fallback_hour_25_rows": hour_25_count,
                "file_sha256s": file_hashes,
            },
        )
        return canonical, manifest
