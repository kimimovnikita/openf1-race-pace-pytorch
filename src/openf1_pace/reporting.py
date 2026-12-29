"""Запись результатов экспериментов. Пути относятся к каталогу выбранного запуска."""

from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from .analysis import scores_by_race, speed_by_track, speed_sensitivity, stability_groups
from .context import feature_coverage
from .experiments import Study
from .features import Splits
from .plots import (
    plot_comparison,
    plot_feature_gains,
    plot_learning,
    plot_training_data,
    plot_verstappen,
)
from .training import TrainingResult


def save_tables(directory: Path, tables: dict[str, pd.DataFrame]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(directory / f"{name}.csv", index=False)


def save_figure(figure: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=145, bbox_inches="tight")


def save_baseline(
    output: Path,
    parts: Splits,
    trained: TrainingResult,
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    sectors: pd.DataFrame,
    driver: pd.DataFrame,
) -> None:
    trained.models.save(output / "models")
    save_tables(
        output,
        {
            "split": parts.counts,
            "predictions_2025": predictions,
            "metrics_2025": metrics.rename_axis("model").reset_index(),
            "sector_metrics_2025": sectors,
            "driver_1_mae_2025": driver.reset_index(),
            **{f"validation_{mode}": curve for mode, curve in trained.validation.items()},
            **{f"final_{mode}": curve for mode, curve in trained.final.items()},
        },
    )
    figures = output / "figures"
    save_figure(plot_training_data(parts.train), figures / "01_training_data.png")
    save_figure(
        plot_learning(trained.validation, trained.epochs), figures / "02_learning_curves.png"
    )
    save_figure(plot_comparison(predictions, metrics), figures / "03_comparison.png")
    save_figure(plot_verstappen(driver), figures / "04_verstappen_2025.png")


def save_study(directory: Path, parts: Splits, calendar: pd.DataFrame, study: Study) -> None:
    races = scores_by_race(study.predictions, calendar)
    save_tables(
        directory,
        {
            "validation_by_seed": study.validation,
            "test_by_seed": study.scores,
            "summary": study.summary,
            "by_race": races,
            "coverage_features": feature_coverage(parts).rename_axis("feature").reset_index(),
            "stability_groups": stability_groups(parts, study.predictions).reset_index(),
            "speed_by_track": speed_by_track(parts.test, races).reset_index(),
            "speed_sensitivity": speed_sensitivity(study.predictions, calendar).reset_index(),
        },
    )
    study.predictions.to_csv(directory / "predictions_2025.csv.gz", index=False, compression="gzip")
    save_figure(plot_feature_gains(study.scores), directory / "gain_by_feature.png")
