"""Подготовка выборки и последовательность экспериментов."""

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import (
    compare_with_last,
    scores_by_race,
    speed_by_track,
    speed_sensitivity,
    stability_groups,
    traffic_by_race,
)
from .cleaning import check_pair, clean_examples
from .config import (
    DATASET,
    DRS,
    FEATURE_STUDY,
    FRONT,
    KEY,
    PEDALS,
    PEERS,
    REAR,
    STUDY,
    TEAMS,
    TRAFFIC_STUDY,
    TRAINING,
)
from .context import add_features, feature_coverage
from .data import RawData, collect_examples, feature_tables, load_bundle, raw_summary
from .evaluation import Baseline, driver_periods, evaluate, score_sectors
from .experiments import Study, run_study
from .features import Splits, split_data
from .inference import SampleComparison, evaluate_samples
from .reporting import (
    save_baseline,
    save_feature_study,
    save_sample_comparison,
    save_tables,
    save_teams,
    save_traffic_study,
)
from .storage import TrafficModels
from .teams import TeamReport, team_report
from .telemetry import RaceTelemetry, load_teams, load_telemetry
from .traffic import add_traffic, traffic_coverage
from .training import train_models

logger = logging.getLogger(__name__)


@dataclass
class Experiments:
    features: Study
    feature_tables: dict[str, pd.DataFrame]
    traffic: Study
    traffic_tables: dict[str, pd.DataFrame]
    traffic_features: pd.DataFrame
    samples: SampleComparison
    teams: TeamReport


def prepare_data(
    raw: RawData, calendar: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    overview = raw_summary(raw, calendar)
    examples, coverage, flags = collect_examples(raw, calendar)
    laps, sectors = feature_tables(examples)
    cleaned = clean_examples(laps, sectors, coverage)
    data = check_pair(cleaned.lap_time, cleaned.sector_times)
    tables = {
        "raw_coverage": overview,
        "coverage": coverage,
        "lap_flags": flags,
        "lap_time_clean": cleaned.lap_time,
        "sector_times_clean": cleaned.sector_times,
        "lap_audit": cleaned.lap_audit,
        "window_audit": cleaned.window_audit,
        "coverage_clean": cleaned.coverage,
    }
    return data, tables


def baseline_results(parts: Splits, calendar: pd.DataFrame) -> Baseline:
    trained = train_models(parts.train, parts.val, parts.dev)
    predictions, metrics = evaluate(parts.test, trained.models)
    return Baseline(
        parts=parts,
        trained=trained,
        predictions=predictions,
        metrics=metrics,
        sectors=score_sectors(parts.test, predictions),
        driver=driver_periods(predictions, calendar),
    )


def feature_results(parts: Splits, calendar: pd.DataFrame) -> tuple[Study, dict[str, pd.DataFrame]]:
    study = run_study(parts)
    races = scores_by_race(study.predictions, calendar)
    tables = {
        "by_race": races,
        "coverage_features": feature_coverage(parts).rename_axis("feature").reset_index(),
        "stability_groups": stability_groups(parts, study.predictions).reset_index(),
        "speed_by_track": speed_by_track(parts.test, races).reset_index(),
        "speed_sensitivity": speed_sensitivity(study.predictions, calendar).reset_index(),
    }
    return study, tables


def traffic_results(
    parts: Splits,
    calendar: pd.DataFrame,
    reference: pd.DataFrame,
    coverage: pd.DataFrame,
) -> tuple[Study, dict[str, pd.DataFrame]]:
    study = run_study(parts, TRAFFIC_STUDY)
    tables = {
        "by_race": traffic_by_race(study.predictions, calendar).reset_index(),
        "comparison": compare_with_last(study, reference).reset_index(),
        "coverage": coverage.reset_index(),
    }
    return study, tables


def check_shared_predictions(features: Study, traffic: Study) -> None:
    #в обоих опытах есть секторная сеть с темпом соперников, сверяю её прогнозы
    pd.testing.assert_frame_equal(features.predictions[KEY], traffic.predictions[KEY])
    for seed in STUDY.seeds:
        np.testing.assert_allclose(
            traffic.predictions[f"sector_base_{seed}"],
            features.predictions[f"sector_peers_{seed}"],
            rtol=0,
            atol=STUDY.history_tolerance_s,
        )


def check_traffic_predictions(samples: SampleComparison, reference: pd.DataFrame) -> None:
    """Сверяю прогнозы на общей части двух выборок для каждого seed."""
    selected = samples.predictions.loc[samples.predictions.filtered].reset_index(drop=True)
    pd.testing.assert_frame_equal(selected[KEY], reference[KEY].reset_index(drop=True))
    columns = [f"sector_traffic_{seed}" for seed in STUDY.seeds]
    np.testing.assert_allclose(
        selected[columns], reference[columns], rtol=0, atol=STUDY.history_tolerance_s
    )


def run_experiments(
    data: pd.DataFrame,
    raw: RawData,
    calendar: pd.DataFrame,
    telemetry: dict[int, RaceTelemetry],
    rosters: pd.DataFrame,
    baseline: Baseline,
) -> Experiments:
    logger.info("Собираю дополнительные признаки")
    extended = add_features(data, raw)
    features = split_data(extended, calendar)
    traffic_data = add_traffic(extended, raw, telemetry)
    traffic = split_data(traffic_data, calendar)
    baseline.parts.check_same_examples(features)
    baseline.parts.check_same_examples(traffic)

    logger.info("Сравниваю скорости, темп соперников и стабильность пилота")
    feature_study, feature_reports = feature_results(features, calendar)
    logger.info("Проверяю интервалы, DRS, газ и торможение")
    traffic_study, traffic_reports = traffic_results(
        traffic, calendar, baseline.predictions, traffic_coverage(traffic_data)
    )
    check_shared_predictions(feature_study, traffic_study)
    for mode in FEATURE_STUDY.modes:
        np.testing.assert_allclose(
            feature_study.predictions[f"{mode}_base_{TRAINING.seed}"],
            baseline.predictions[mode],
            atol=STUDY.history_tolerance_s,
            rtol=0,
        )
    if traffic_study.traffic_models is None:
        raise ValueError("Нет обученных сетей с обоими интервалами")
    samples = evaluate_samples(raw, calendar, telemetry, traffic.test, traffic_study.traffic_models)
    check_traffic_predictions(samples, traffic_study.predictions)
    traffic_features = traffic_data[KEY + PEERS + FRONT + REAR + DRS + PEDALS]
    teams = team_report(
        traffic_study.predictions, rosters, traffic.test, baseline.predictions, calendar
    )
    return Experiments(
        features=feature_study,
        feature_tables=feature_reports,
        traffic=traffic_study,
        traffic_tables=traffic_reports,
        traffic_features=traffic_features,
        samples=samples,
        teams=teams,
    )


def run(
    source: Path, output: Path, *, experiments: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Запускает расчёты и сохраняет результаты в выбранной папке."""
    raw, calendar = load_bundle(source)
    if experiments:
        logger.info("Загружаю интервалы и телеметрию по кругам")
        telemetry = load_telemetry(source.parent / DATASET.traffic_file, calendar)
        rosters = load_teams(source.parent / TEAMS.roster_file, calendar)
    logger.info("Отбираю круги по %d гонкам", len(calendar))
    data, tables = prepare_data(raw, calendar)
    parts = split_data(data, calendar)
    logger.info("Обучаю прямую и секторную сети")
    baseline = baseline_results(parts, calendar)
    save_tables(output / "data", tables)
    save_baseline(output, baseline)
    logger.info(
        "Гонок: %d. Примеров: %d. Тестовых кругов: %d", len(calendar), len(data), len(parts.test)
    )
    logger.info("MAE исходных моделей, с\n%s", baseline.metrics["MAE_s"].round(5).to_string())
    if experiments:
        study = run_experiments(data, raw, calendar, telemetry, rosters, baseline)
        save_feature_study(output / "experiments", study.features, study.feature_tables)
        save_traffic_study(
            output / "traffic", study.traffic, study.traffic_tables, study.traffic_features
        )
        save_sample_comparison(output / "traffic", study.samples)
        save_teams(output / "teams", study.teams)
        logger.info(
            "MAE с обоими интервалами, с\n%s", study.samples.metrics.round(5).to_string(index=False)
        )
    logger.info("Результаты сохранены в %s", output.resolve())
    return baseline.predictions, baseline.metrics, baseline.driver


def run_prediction(source: Path, model_dir: Path, output: Path) -> SampleComparison:
    """Воспроизводит оба результата по сохранённым сетям без обучения."""
    models = TrafficModels.load(model_dir)
    raw, calendar = load_bundle(source)
    season = calendar.loc[calendar.year.eq(DATASET.test_year)]
    telemetry = load_telemetry(source.parent / DATASET.traffic_file, season)
    test, _ = prepare_data(raw, season)
    result = evaluate_samples(raw, calendar, telemetry, test.sort_values(KEY), models)
    save_sample_comparison(output, result)
    logger.info(
        "MAE с обоими интервалами, с\n%s", result.metrics.round(5).to_string(index=False)
    )
    logger.info("Результаты сохранены в %s", output.resolve())
    return result
