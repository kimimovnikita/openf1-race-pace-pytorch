"""Последовательность подготовки данных, обучения и оценки."""

import logging
from pathlib import Path

import pandas as pd

from .cleaning import check_pair, clean_examples
from .context import add_features
from .data import RawData, collect_examples, feature_tables, load_bundle, raw_summary
from .evaluation import driver_periods, evaluate, score_sectors
from .experiments import run_study
from .features import split_data
from .reporting import save_baseline, save_study, save_tables
from .training import train_models

logger = logging.getLogger(__name__)


def prepare_data(
    raw: RawData, calendar: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    overview = raw_summary(raw, calendar)
    examples, coverage, flags = collect_examples(raw, calendar)
    laps, sectors = feature_tables(examples)
    clean_laps, clean_sectors, audit, decisions, counts = clean_examples(laps, sectors, coverage)
    data = check_pair(clean_laps, clean_sectors)
    logger.info("Гонок: %d. Пригодных примеров: %d из %d", len(calendar), len(data), len(examples))
    tables = {
        "raw_coverage": overview,
        "coverage": coverage,
        "lap_flags": flags,
        "lap_time_clean": clean_laps,
        "sector_times_clean": clean_sectors,
        "lap_audit": audit,
        "window_audit": decisions,
        "coverage_clean": counts,
    }
    return data, tables


def run(
    source: Path, output: Path, *, experiments: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw, calendar = load_bundle(source)
    data, tables = prepare_data(raw, calendar)
    save_tables(output / "data", tables)
    parts = split_data(data, calendar)
    trained = train_models(parts.train, parts.val, parts.dev)
    predictions, metrics = evaluate(parts.test, trained.models)
    sectors = score_sectors(parts.test, predictions)
    driver = driver_periods(predictions, calendar)
    save_baseline(output, parts, trained, predictions, metrics, sectors, driver)
    logger.info("Ошибки за тестовый сезон, с\n%s", metrics[["MAE_s", "RMSE_s"]].round(5))
    logger.info("MAE Ферстаппена по периодам\n%s", driver.round(4))

    if experiments:
        extended = split_data(add_features(data, raw), calendar)
        study = run_study(extended)
        save_study(output / "experiments", extended, calendar, study)
        logger.info(
            "Опыты с признаками\n%s", study.summary[["mode", "variant", "MAE_s", "gain_ms"]]
        )
    logger.info("Результаты сохранены в %s", output.resolve())
    return predictions, metrics, driver
