"""Generate comparison charts and JSON/CSV evaluation reports."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from energicore.evaluation.backtesting import BacktestResult


def save_evaluation_charts(
    comparison_df: pd.DataFrame,
    backtest_results: list[BacktestResult],
    figures_dir: Path,
    best_model_name: str,
) -> list[Path]:
    """Generate model comparison, horizon-wise MAE/RMSE, and actual-vs-predicted residual plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved: list[Path] = []

    # 1. Overall Validation vs Test MAE/RMSE bar chart
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    sns.barplot(data=comparison_df, x="model_name", y="mae", hue="split", ax=axes[0])
    axes[0].set_title("Model Comparison — Mean Absolute Error (MAE)")
    axes[0].set_xlabel("Model")
    axes[0].set_ylabel("MAE (kWh)")
    axes[0].tick_params(axis="x", rotation=25)

    sns.barplot(data=comparison_df, x="model_name", y="wape_pct", hue="split", ax=axes[1])
    axes[1].set_title("Model Comparison — WAPE (%)")
    axes[1].set_xlabel("Model")
    axes[1].set_ylabel("WAPE (%)")
    axes[1].tick_params(axis="x", rotation=25)

    fig.tight_layout()
    p1 = figures_dir / "11_model_comparison_bar.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Horizon-wise MAE & RMSE on Validation split
    val_results = [r for r in backtest_results if r.split_name == "validation"]
    if val_results:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
        for res in val_results:
            hm = res.horizon_metrics
            axes[0].plot(hm["horizon"], hm["mae"], marker=".", label=res.model_name)
            axes[1].plot(hm["horizon"], hm["rmse"], marker=".", label=res.model_name)
        axes[0].set_title("Validation Horizon-Wise MAE (Hours +1 to +24)")
        axes[0].set_xlabel("Forecast Horizon (Hours)")
        axes[0].set_ylabel("MAE (kWh)")
        axes[0].legend(fontsize=8)

        axes[1].set_title("Validation Horizon-Wise RMSE (Hours +1 to +24)")
        axes[1].set_xlabel("Forecast Horizon (Hours)")
        axes[1].set_ylabel("RMSE (kWh)")
        axes[1].legend(fontsize=8)

        fig.tight_layout()
        p2 = figures_dir / "12_horizon_wise_mae_rmse.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        saved.append(p2)

    # 3. Best model Test Actual vs Predicted & Residual Distribution
    test_best = [
        r for r in backtest_results
        if r.split_name == "test" and r.model_name == best_model_name
    ]
    if test_best:
        fc = test_best[0].forecasts_df.sort_values("target_timestamp")
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
        sample_fc = fc.iloc[: min(336, len(fc))]  # First 14 days of test
        axes[0].plot(sample_fc["target_timestamp"], sample_fc["actual_demand"] / 1000.0, label="Actual", linewidth=1.4)
        axes[0].plot(sample_fc["target_timestamp"], sample_fc["predicted_demand"] / 1000.0, label="Predicted", linewidth=1.2, linestyle="--")
        axes[0].set_title(f"Test Actual vs Predicted ({best_model_name}, First 14 Days)")
        axes[0].set_xlabel("Timestamp")
        axes[0].set_ylabel("Demand (MWh)")
        axes[0].tick_params(axis="x", rotation=25)
        axes[0].legend()

        axes[1].hist(fc["residual"] / 1000.0, bins=60, color="#1f77b4", edgecolor="white", alpha=0.85)
        axes[1].axvline(0.0, color="#d62728", linestyle="--", linewidth=1.5)
        axes[1].set_title(f"Test Residual Distribution ({best_model_name})")
        axes[1].set_xlabel("Residual: Actual - Predicted (MWh)")
        axes[1].set_ylabel("Count")

        fig.tight_layout()
        p3 = figures_dir / "13_actual_vs_predicted_and_residuals.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        saved.append(p3)

    return saved


def save_comparison_outputs(
    comparison_df: pd.DataFrame,
    backtest_results: list[BacktestResult],
    comparison_dir: Path,
    best_model_name: str,
) -> dict[str, Path]:
    """Persist model_comparison.csv, model_comparison.json, and horizon_metrics.csv."""
    comparison_dir.mkdir(parents=True, exist_ok=True)
    csv_path = comparison_dir / "model_comparison.csv"
    json_path = comparison_dir / "model_comparison.json"
    horizon_path = comparison_dir / "horizon_metrics.csv"

    comparison_df.to_csv(csv_path, index=False)
    json_path.write_text(
        json.dumps(
            {
                "selected_validation_model": best_model_name,
                "results": comparison_df.to_dict(orient="records"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    horizon_frames = []
    for res in backtest_results:
        hm = res.horizon_metrics.copy()
        hm.insert(0, "split", res.split_name)
        hm.insert(0, "model_name", res.model_name)
        horizon_frames.append(hm)
    if horizon_frames:
        pd.concat(horizon_frames, ignore_index=True).to_csv(horizon_path, index=False)

    return {
        "model_comparison_csv": csv_path,
        "model_comparison_json": json_path,
        "horizon_metrics_csv": horizon_path,
    }
