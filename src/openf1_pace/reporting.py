"""Запись результатов экспериментов. Пути относятся к каталогу выбранного запуска."""

from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from .evaluation import Baseline
from .experiments import Study
from .inference import SampleComparison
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


def save_tables(directory: Path, tables: dict[str, pd.DataFrame]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(directory / f"{name}.csv", index=False)


def save_figure(figure: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=145, bbox_inches="tight")


def save_baseline(output: Path, baseline: Baseline) -> None:
    trained = baseline.trained
    trained.models.save(output / "models")
    save_tables(
        output,
        {
            "split": baseline.parts.counts,
            "predictions_2025": baseline.predictions,
            "metrics_2025": baseline.metrics.rename_axis("model").reset_index(),
            "sector_metrics_2025": baseline.sectors,
            "driver_1_mae_2025": baseline.driver.reset_index(),
            **{f"validation_{mode}": curve for mode, curve in trained.validation.items()},
            **{f"final_{mode}": curve for mode, curve in trained.final.items()},
        },
    )
    figures = output / "figures"
    save_figure(plot_training_data(baseline.parts.train), figures / "01_training_data.png")
    save_figure(
        plot_learning(trained.validation, trained.epochs), figures / "02_learning_curves.png"
    )
    save_figure(
        plot_comparison(baseline.predictions, baseline.metrics), figures / "03_comparison.png"
    )
    save_figure(plot_verstappen(baseline.driver), figures / "04_verstappen_2025.png")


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
    if study.traffic_models is None:
        raise ValueError("Нет обученных сетей с обоими интервалами")
    study.traffic_models.save(directory.parent / "models" / "traffic")
    save_study(directory, study, tables)
    features.to_csv(directory / "features.csv.gz", compression="gzip", index=False)
    save_figure(plot_traffic_gains(study.scores), directory / "traffic_gains.png")


def save_sample_comparison(directory: Path, result: SampleComparison) -> None:
    save_tables(directory, {"sample_comparison": result.metrics})
    result.predictions.to_csv(
        directory / "extended_predictions.csv.gz", compression="gzip", index=False
    )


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
