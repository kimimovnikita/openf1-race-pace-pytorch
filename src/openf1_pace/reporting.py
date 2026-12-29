"""Запись результатов экспериментов. Пути относятся к каталогу выбранного запуска."""

from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from .experiments import Study
from .features import Splits
from .plots import (
    plot_comparison,
    plot_feature_gains,
    plot_learning,
    plot_teams,
    plot_traffic_gains,
    plot_training_data,
    plot_verstappen,
)
from .teams import TeamReport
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


def save_study(directory: Path, study: Study, tables: dict[str, pd.DataFrame]) -> None:
    save_tables(
        directory,
        {
            "validation_by_seed": study.validation,
            "test_by_seed": study.scores,
            "summary": study.summary,
            **tables,
        },
    )
    study.predictions.to_csv(directory / "predictions_2025.csv.gz", index=False, compression="gzip")


def save_feature_study(directory: Path, study: Study, tables: dict[str, pd.DataFrame]) -> None:
    save_study(directory, study, tables)
    save_figure(plot_feature_gains(study.scores), directory / "gain_by_feature.png")


def save_traffic_study(
    directory: Path, study: Study, tables: dict[str, pd.DataFrame], features: pd.DataFrame
) -> None:
    save_study(directory, study, tables)
    features.to_csv(directory / "features.csv.gz", compression="gzip", index=False)
    save_figure(plot_traffic_gains(study.scores), directory / "traffic_gains.png")


def save_teams(directory: Path, report: TeamReport) -> None:
    save_tables(
        directory,
        {
            "groups": report.groups.reset_index(),
            "teams": report.teams.reset_index(),
            "drivers": report.drivers.reset_index(),
            "races": report.races.reset_index(),
            "traffic": report.traffic.reset_index(),
            "seeds": report.seeds.reset_index(),
            "comparison": report.comparison.reset_index(),
            "adjusted_gap": pd.DataFrame({"gap_ms": [report.adjusted_gap_ms]}),
        },
    )
    total = report.teams.contribution_ms.sum() / 1000
    save_figure(plot_teams(report.teams, report.team_groups, total), directory / "mae_by_team.png")
