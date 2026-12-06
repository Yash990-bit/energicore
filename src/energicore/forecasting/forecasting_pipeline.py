"""End-to-end Phase 2 forecasting, backtesting, model selection, and artifact pipeline."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml

from energicore.config.settings import get_project_root
from energicore.evaluation.backtesting import BacktestResult, run_rolling_backtest
from energicore.evaluation.evaluation_reports import save_comparison_outputs, save_evaluation_charts
from energicore.evaluation.model_comparison import (
    build_comparison_table,
    select_best_validation_model,
)
from energicore.features.feature_pipeline import (
    FeatureConfig,
    build_horizon_dataset,
    save_feature_summary,
)
from energicore.forecasting.base import BaseForecaster
from energicore.forecasting.moving_average import MovingAverageForecaster
from energicore.forecasting.naive import NaiveForecaster
from energicore.forecasting.seasonal_naive import SeasonalNaiveForecaster
from energicore.utils.logging_config import get_logger, log_stage, setup_logging


def load_forecasting_config(
    config_path: str | Path | None = None,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Load and validate Phase 2 forecasting YAML configuration."""
    root = Path(project_root).resolve() if project_root else get_project_root()
    cfg_file = Path(config_path) if config_path else root / "configs" / "forecasting_config.yaml"
    if not cfg_file.is_absolute():
        cfg_file = (root / cfg_file).resolve()
    if not cfg_file.exists():
        raise FileNotFoundError(f"Forecasting config not found: {cfg_file}")

    cfg: dict[str, Any] = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    horizon = int(cfg["forecasting"]["horizon"])
    if horizon < 1 or horizon > 168:
        raise ValueError(f"Invalid forecasting.horizon={horizon}; must be between 1 and 168.")

    target_path = root / cfg["data"]["target_path"]
    split_path = root / cfg["data"]["split_metadata_path"]
    if not target_path.exists():
        raise FileNotFoundError(f"Target dataset not found: {target_path}")
    if not split_path.exists():
        raise FileNotFoundError(f"Split metadata not found: {split_path}")

    cfg["_project_root"] = str(root)
    return cfg


def _build_baseline_models(cfg: dict[str, Any]) -> list[BaseForecaster]:
    unit = cfg["data"]["target_unit"]
    models: list[BaseForecaster] = [
        NaiveForecaster(target_unit=unit),
        SeasonalNaiveForecaster(season_length=24, target_unit=unit),
        SeasonalNaiveForecaster(season_length=168, target_unit=unit),
    ]
    for win in cfg["models"]["moving_average_windows"]:
        models.append(MovingAverageForecaster(window=int(win), target_unit=unit))
    return models


def run_forecasting_pipeline(
    models_selector: str = "all",
    config_path: str | Path | None = None,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Run training, validation backtesting, model selection, and final test evaluation."""
    cfg = load_forecasting_config(config_path=config_path, project_root=project_root)
    root = Path(cfg["_project_root"])
    setup_logging(level=cfg["logging"]["level"])
    logger = get_logger("forecasting.pipeline")

    target_path = root / cfg["data"]["target_path"]
    split_path = root / cfg["data"]["split_metadata_path"]
    ts_col = cfg["data"]["timestamp_column"]
    target_col = cfg["data"]["target_column"]
    target_unit = cfg["data"]["target_unit"]
    horizon = int(cfg["forecasting"]["horizon"])
    stride = int(cfg["forecasting"]["backtest_stride_hours"])
    min_hist = int(cfg["forecasting"]["min_history_hours"])
    seed = int(cfg["models"]["random_seed"])

    models_dir = root / cfg["paths"]["models_dir"]
    metadata_dir = root / cfg["paths"]["metadata_dir"]
    predictions_dir = root / cfg["paths"]["predictions_dir"]
    reports_dir = root / cfg["paths"]["reports_dir"]
    comparison_dir = root / cfg["paths"]["comparison_dir"]
    figures_dir = root / cfg["paths"]["figures_dir"]

    for d in [models_dir, metadata_dir, predictions_dir, reports_dir, comparison_dir, figures_dir]:
        d.mkdir(parents=True, exist_ok=True)

    with log_stage("1. Load Target & Split Boundaries", logger):
        df = pd.read_parquet(target_path)
        if ts_col not in df.columns or target_col not in df.columns:
            raise KeyError(f"Target dataset missing ({ts_col}, {target_col}).")
        df[ts_col] = pd.to_datetime(df[ts_col])
        df = df.sort_values(ts_col).reset_index(drop=True)
        splits = json.loads(split_path.read_text(encoding="utf-8"))

        tr_start, tr_end = splits["train"]["start"], splits["train"]["end"]
        va_start, va_end = splits["validation"]["start"], splits["validation"]["end"]
        te_start, te_end = splits["test"]["start"], splits["test"]["end"]

    feat_cfg = FeatureConfig(
        lags=tuple(cfg["features"]["lags"]),
        rolling_windows=tuple(cfg["features"]["rolling_windows"]),
        rolling_stats=tuple(cfg["features"]["rolling_stats"]),
        include_cyclical=bool(cfg["features"]["calendar"]["include_cyclical"]),
        include_annual_cyclical=bool(cfg["features"]["calendar"]["include_annual_cyclical"]),
    )

    with log_stage("2. Feature Schema Validation & Summary", logger):
        X_sample, _, _ = build_horizon_dataset(
            df[df[ts_col] <= pd.Timestamp(tr_end)],
            horizon=1,
            timestamp_column=ts_col,
            target_column=target_col,
            config=feat_cfg,
        )
        feat_summary = save_feature_summary(
            X_sample, reports_dir / "feature_summary.json", feat_cfg
        )
        (metadata_dir / "feature_schema.json").write_text(
            json.dumps({"feature_names": feat_summary["feature_names"], "dtypes": feat_summary["dtypes"]}, indent=2),
            encoding="utf-8",
        )

    selector = models_selector.lower()
    run_baselines = selector in {"all", "baseline", "baselines"}
    run_lgbm = selector in {"all", "lightgbm"}
    run_timesfm = selector in {"all", "timesfm"} and bool(cfg["models"]["timesfm"]["enabled"])

    all_backtests: list[BacktestResult] = []
    train_durations: dict[str, float] = {}
    feature_configs: dict[str, str] = {}
    model_params_map: dict[str, str] = {}

    train_df = df[df[ts_col] <= pd.Timestamp(tr_end)].copy()
    val_df = df[(df[ts_col] >= pd.Timestamp(va_start)) & (df[ts_col] <= pd.Timestamp(va_end))].copy()
    train_val_df = df[df[ts_col] <= pd.Timestamp(va_end)].copy()

    # 3. Baselines
    if run_baselines:
        with log_stage("3. Baseline Validation & Test Backtesting", logger):
            for base_model in _build_baseline_models(cfg):
                feature_configs[base_model.model_name] = "history_only"
                model_params_map[base_model.model_name] = json.dumps({"target_unit": target_unit})
                val_res = run_rolling_backtest(
                    base_model, df, "validation", va_start, va_end,
                    horizon=horizon, stride_hours=stride, min_history_hours=min_hist,
                    timestamp_column=ts_col, target_column=target_col, target_unit=target_unit,
                )
                test_res = run_rolling_backtest(
                    base_model, df, "test", te_start, te_end,
                    horizon=horizon, stride_hours=stride, min_history_hours=min_hist,
                    timestamp_column=ts_col, target_column=target_col, target_unit=target_unit,
                )
                all_backtests.extend([val_res, test_res])

    # 4. LightGBM Direct Multi-Horizon
    if run_lgbm:
        from energicore.forecasting.lightgbm_model import DirectLightGBMForecaster

        with log_stage("4. Train & Validate Direct LightGBM", logger):
            lgb_params = dict(cfg["models"]["lightgbm"])
            early_stop = int(lgb_params.pop("early_stopping_rounds", 50))
            lgb_model_val = DirectLightGBMForecaster(
                horizon=horizon,
                feature_config=feat_cfg,
                lgb_params=lgb_params,
                early_stopping_rounds=early_stop,
                random_seed=seed,
                target_unit=target_unit,
            )
            lgb_model_val.fit(
                train_df=train_df,
                val_df=val_df,
                timestamp_column=ts_col,
                target_column=target_col,
                train_end=tr_end,
                val_start=va_start,
                val_end=va_end,
            )
            train_durations[lgb_model_val.model_name] = lgb_model_val.training_duration_seconds
            feature_configs[lgb_model_val.model_name] = f"{len(lgb_model_val.feature_names)} features (lags+rolling+target_calendar)"
            model_params_map[lgb_model_val.model_name] = json.dumps(lgb_model_val.lgb_params)

            val_res_lgb = run_rolling_backtest(
                lgb_model_val, df, "validation", va_start, va_end,
                horizon=horizon, stride_hours=stride, min_history_hours=min_hist,
                timestamp_column=ts_col, target_column=target_col, target_unit=target_unit,
            )
            all_backtests.append(val_res_lgb)

            # Refit on train + validation (strictly <= val_end) using median best iteration
            median_iters = int(np.median(list(lgb_model_val.best_iterations.values()))) if lgb_model_val.best_iterations else lgb_params["n_estimators"]
            refit_params = dict(lgb_params)
            refit_params["n_estimators"] = max(20, median_iters)
            lgb_model_final = DirectLightGBMForecaster(
                horizon=horizon,
                feature_config=feat_cfg,
                lgb_params=refit_params,
                early_stopping_rounds=early_stop,
                random_seed=seed,
                target_unit=target_unit,
            )
            lgb_model_final.fit(
                train_df=train_val_df,
                val_df=None,
                timestamp_column=ts_col,
                target_column=target_col,
                train_end=va_end,
            )
            lgb_model_final.save(models_dir / "lightgbm")

            test_res_lgb = run_rolling_backtest(
                lgb_model_final, df, "test", te_start, te_end,
                horizon=horizon, stride_hours=stride, min_history_hours=min_hist,
                timestamp_column=ts_col, target_column=target_col, target_unit=target_unit,
            )
            all_backtests.append(test_res_lgb)

    # 5. TimesFM Benchmark (isolated subprocess to avoid macOS libomp/torch collision)
    timesfm_status = "NOT_RUN"
    timesfm_error: str | None = None
    if run_timesfm:
        with log_stage("5. TimesFM 2.5 Pretrained Benchmark", logger):
            try:
                tfm_cfg = cfg["models"]["timesfm"]
                with tempfile.TemporaryDirectory() as tmp_dir:
                    from energicore.observability.tracing import generate_correlation_id, traced_operation

                    corr_id = generate_correlation_id()
                    env = os.environ.copy()
                    env.setdefault("HF_HUB_DISABLE_XET", "1")
                    env["PYTHONPATH"] = str(root / "src")
                    env["ENERGICORE_CORRELATION_ID"] = corr_id
                    cmd = [
                        sys.executable,
                        "-m",
                        "energicore.forecasting.timesfm_model",
                        "--target-path", str(target_path),
                        "--split-path", str(split_path),
                        "--out-dir", tmp_dir,
                        "--repo-id", str(tfm_cfg["repo_id"]),
                        "--context-length", str(int(tfm_cfg["context_length"])),
                        "--horizon", str(horizon),
                        "--stride-hours", str(stride),
                        "--min-history-hours", str(min_hist),
                        "--timestamp-column", ts_col,
                        "--target-column", target_col,
                        "--target-unit", target_unit,
                    ]
                    with traced_operation(
                        "timesfm.subprocess",
                        attributes={"forecast.model": "timesfm_2p5_200m", "correlation.id": corr_id},
                    ) as span:
                        proc = subprocess.run(cmd, env=env, check=False)
                        span.set_attribute("subprocess.returncode", int(proc.returncode))
                        if proc.returncode != 0:
                            raise RuntimeError(f"TimesFM subprocess exited with code {proc.returncode}")

                    meta = json.loads((Path(tmp_dir) / "timesfm_meta.json").read_text(encoding="utf-8"))
                    tfm_name = meta["model_name"]
                    feature_configs[tfm_name] = f"zero_shot_context_{int(tfm_cfg['context_length'])}h"
                    model_params_map[tfm_name] = json.dumps(
                        {"repo_id": tfm_cfg["repo_id"], "context_length": int(tfm_cfg["context_length"])}
                    )
                    for split_name in ["validation", "test"]:
                        sm = meta[split_name]
                        all_backtests.append(
                            BacktestResult(
                                model_name=tfm_name,
                                model_version=meta["model_version"],
                                split_name=split_name,
                                horizon=horizon,
                                stride_hours=stride,
                                valid_origins=sm["valid_origins"],
                                excluded_origins=sm["excluded_origins"],
                                exclusion_reasons=sm["exclusion_reasons"],
                                inference_duration_seconds=sm["inference_duration_seconds"],
                                overall_metrics=sm["overall_metrics"],
                                horizon_metrics=pd.read_parquet(Path(tmp_dir) / f"{split_name}_horizon.parquet"),
                                forecasts_df=pd.read_parquet(Path(tmp_dir) / f"{split_name}_forecasts.parquet"),
                            )
                        )
                timesfm_status = "SUCCESS"
            except Exception as exc:
                timesfm_status = "FAILED"
                timesfm_error = str(exc)
                logger.warning("TimesFM benchmark failed gracefully (continuing pipeline): %s", exc)

    if not all_backtests:
        raise RuntimeError(f"No models were evaluated for selector={models_selector!r}.")

    # 6. Comparison, Model Selection & Persistence
    with log_stage("6. Model Comparison, Selection & Artifact Persistence", logger):
        comparison_df = build_comparison_table(
            all_backtests,
            training_durations=train_durations,
            feature_configs=feature_configs,
            model_params=model_params_map,
        )
        best_model = select_best_validation_model(comparison_df)
        save_comparison_outputs(comparison_df, all_backtests, comparison_dir, best_model)
        save_evaluation_charts(comparison_df, all_backtests, figures_dir, best_model)

        val_forecasts = pd.concat(
            [r.forecasts_df for r in all_backtests if r.split_name == "validation"],
            ignore_index=True,
        )
        test_forecasts = pd.concat(
            [r.forecasts_df for r in all_backtests if r.split_name == "test"],
            ignore_index=True,
        )
        val_forecasts.to_parquet(predictions_dir / "validation_forecasts.parquet", index=False)
        test_forecasts.to_parquet(predictions_dir / "test_forecasts.parquet", index=False)

        registry = {
            "experiment_id": f"phase2_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "selected_validation_model": best_model,
            "timesfm_status": timesfm_status,
            "timesfm_error": timesfm_error,
            "splits": splits,
            "random_seed": seed,
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "scikit_learn": sklearn.__version__,
                "joblib": joblib.__version__,
                "pandas": pd.__version__,
                "numpy": np.__version__,
            },
            "comparison_summary": comparison_df.to_dict(orient="records"),
        }
        (metadata_dir / "model_registry.json").write_text(
            json.dumps(registry, indent=2), encoding="utf-8"
        )

    logger.info("Phase 2 forecasting pipeline complete. Selected model (validation): %s", best_model)
    return {
        "selected_model": best_model,
        "timesfm_status": timesfm_status,
        "comparison_df": comparison_df,
        "registry_path": metadata_dir / "model_registry.json",
    }
