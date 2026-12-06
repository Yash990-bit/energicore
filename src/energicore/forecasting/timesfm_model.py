"""Isolated TimesFM 2.5 pretrained foundation model adapter for zero-shot forecasting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from energicore.forecasting.base import BaseForecaster
from energicore.utils.logging_config import get_logger

logger = get_logger("forecasting.timesfm")


class TimesFMForecaster(BaseForecaster):
    """Zero-shot pretrained TimesFM 2.5 (200M PyTorch) adapter.

    This adapter performs pretrained inference only (no fine-tuning).
    """

    model_name = "timesfm_2p5_200m"

    def __init__(
        self,
        repo_id: str = "google/timesfm-2.5-200m-pytorch",
        context_length: int = 512,
        max_horizon: int = 24,
        target_unit: str = "kWh",
        _backend_model: Any | None = None,
    ) -> None:
        super().__init__(target_unit=target_unit)
        if context_length < 16:
            raise ValueError("context_length must be >= 16.")
        self.repo_id = repo_id
        self.model_version = repo_id
        self.context_length = context_length
        self.max_horizon = max_horizon
        self._model = _backend_model

    def load_model(self) -> None:
        """Lazily load and compile the pretrained TimesFM 2.5 PyTorch checkpoint."""
        if self._model is not None:
            return
        try:
            import timesfm
        except ImportError as exc:
            raise RuntimeError(
                "timesfm package is not installed in the active environment."
            ) from exc

        logger.info("Loading pretrained TimesFM checkpoint: %s", self.repo_id)
        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(self.repo_id)
        model.compile(
            timesfm.ForecastConfig(
                max_context=self.context_length,
                max_horizon=max(self.max_horizon, 24),
                normalize_inputs=True,
                use_continuous_quantile_head=False,
                force_flip_invariance=True,
                infer_is_positive=True,
            )
        )
        self._model = model
        logger.info("TimesFM compiled (max_context=%d, max_horizon=%d).", self.context_length, max(self.max_horizon, 24))

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame | None = None,
        **kwargs: Any,
    ) -> "TimesFMForecaster":
        """Pretrained zero-shot model: ensures checkpoint is loaded; performs no training."""
        self.load_model()
        return self

    def predict_horizon(
        self,
        history_df: pd.DataFrame,
        origin_timestamp: pd.Timestamp,
        horizon: int = 24,
        timestamp_column: str = "timestamp",
        target_column: str = "total_consumption",
    ) -> pd.DataFrame:
        if horizon > self.max_horizon:
            raise ValueError(f"Requested horizon {horizon} exceeds max_horizon {self.max_horizon}.")
        self.load_model()

        origin_ts = pd.Timestamp(origin_timestamp)
        hist = history_df[pd.to_datetime(history_df[timestamp_column]) <= origin_ts].sort_values(
            timestamp_column
        )
        if hist.empty:
            raise ValueError(f"No historical observations <= {origin_ts}.")

        ctx = hist[target_column].iloc[-self.context_length :].to_numpy(dtype=np.float32)
        if not np.all(np.isfinite(ctx)):
            raise ValueError("Context window contains non-finite values.")

        point_forecast, _ = self._model.forecast(horizon=horizon, inputs=[ctx])
        preds = np.asarray(point_forecast, dtype=np.float64)
        if preds.ndim == 2:
            preds = preds[0]
        if preds.shape != (horizon,):
            raise ValueError(f"Unexpected TimesFM forecast shape {preds.shape}; expected ({horizon},).")
        if not np.all(np.isfinite(preds)):
            raise ValueError("TimesFM returned non-finite forecast values.")

        return self._build_forecast_frame(origin_ts, preds, horizon)


def _cli_main() -> int:
    """Isolated subprocess entrypoint to run TimesFM 2.5 backtesting without libomp conflicts."""
    import argparse
    import json
    from pathlib import Path
    from energicore.evaluation.backtesting import run_rolling_backtest
    from energicore.utils.logging_config import setup_logging

    parser = argparse.ArgumentParser()
    parser.add_argument("--target-path", required=True)
    parser.add_argument("--split-path", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--repo-id", default="google/timesfm-2.5-200m-pytorch")
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--stride-hours", type=int, default=24)
    parser.add_argument("--min-history-hours", type=int, default=168)
    parser.add_argument("--timestamp-column", default="timestamp")
    parser.add_argument("--target-column", default="total_consumption")
    parser.add_argument("--target-unit", default="kWh")
    args = parser.parse_args()

    setup_logging("INFO")
    df = pd.read_parquet(args.target_path)
    df[args.timestamp_column] = pd.to_datetime(df[args.timestamp_column])
    splits = json.loads(Path(args.split_path).read_text(encoding="utf-8"))

    tfm = TimesFMForecaster(
        repo_id=args.repo_id,
        context_length=args.context_length,
        max_horizon=args.horizon,
        target_unit=args.target_unit,
    )
    tfm.load_model()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {"model_name": tfm.model_name, "model_version": tfm.model_version}
    for split_name in ["validation", "test"]:
        res = run_rolling_backtest(
            tfm,
            df,
            split_name,
            splits[split_name]["start"],
            splits[split_name]["end"],
            horizon=args.horizon,
            stride_hours=args.stride_hours,
            min_history_hours=args.min_history_hours,
            timestamp_column=args.timestamp_column,
            target_column=args.target_column,
            target_unit=args.target_unit,
        )
        res.forecasts_df.to_parquet(out_dir / f"{split_name}_forecasts.parquet", index=False)
        res.horizon_metrics.to_parquet(out_dir / f"{split_name}_horizon.parquet", index=False)
        meta[split_name] = {
            "valid_origins": res.valid_origins,
            "excluded_origins": res.excluded_origins,
            "exclusion_reasons": res.exclusion_reasons,
            "inference_duration_seconds": res.inference_duration_seconds,
            "overall_metrics": res.overall_metrics,
        }
    (out_dir / "timesfm_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
