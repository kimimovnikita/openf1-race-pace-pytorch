"""Тест моделей и расчёт ошибок на трёх отрезках сезона."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from .config import (
    CONTEXT,
    DATASET,
    INPUTS,
    KEY,
    LAP_TARGET,
    LAPS,
    METHODS,
    SECTOR_TARGETS,
    SPLITS,
    STUDY,
)
from .features import Splits, encode
from .model import predict
from .storage import Models
from .training import TrainingResult


@dataclass
class Baseline:
    parts: Splits
    trained: TrainingResult
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    sectors: pd.DataFrame
    driver: pd.DataFrame


def measures(y: ArrayLike, p: ArrayLike) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if y.ndim != 1 or not y.size or y.shape != p.shape:
        raise ValueError("Для метрик нужны два непустых одномерных массива одинакового размера")
    error = y - p
    if not np.isfinite(error).all():
        raise ValueError("Пропуск или бесконечность при расчёте ошибки")
    return {
        "MAE_s": np.abs(error).mean(),
        "RMSE_s": np.sqrt(np.mean(error**2)),
        "median_abs_s": np.median(np.abs(error)),
        "P90_s": np.quantile(np.abs(error), 0.90),
    }


def forecast(inputs: pd.DataFrame, fitted: Models) -> pd.DataFrame:
    models, encoders, coefficients = fitted.networks, fitted.encoders, fitted.linear

    direct = predict(models["direct"], inputs, "direct", encoders["direct"]).ravel()

    sector = predict(models["sector"], inputs, "sector", encoders["sector"])
    last = inputs[LAPS[0]].to_numpy()

    linear = (
        last + coefficients[0] + encode(inputs, "direct", encoders["direct"]) @ coefficients[1:]
    )
    return pd.DataFrame(
        {
            "last": last,
            "mean3": inputs[LAPS].mean(axis=1).to_numpy(),
            "linear": linear,
            "direct": direct,
            "sector": sector.sum(axis=1),
            "pred_S1": sector[:, 0],
            "pred_S2": sector[:, 1],
            "pred_S3": sector[:, 2],
        },
        index=inputs.index,
    )


def evaluate(frame: pd.DataFrame, fitted: Models) -> tuple[pd.DataFrame, pd.DataFrame]:
    preds = forecast(frame[INPUTS], fitted)
    if not preds.index.equals(frame.index):
        raise ValueError("Порядок прогнозов отличается от порядка примеров")

    results = frame[KEY + CONTEXT + [LAP_TARGET] + SECTOR_TARGETS].join(preds)
    scores = pd.DataFrame({name: measures(frame[LAP_TARGET], preds[name]) for name in METHODS}).T
    scores["gain_vs_last_pct"] = 100 * (1 - scores.MAE_s / scores.loc["last", "MAE_s"])
    for mode in ("direct", "sector"):
        results[f"abs_error_{mode}"] = (results[mode] - results[LAP_TARGET]).abs()
    return results, scores.sort_values("MAE_s")


def score_sectors(test: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    sector_scores = []
    for i, col in enumerate(SECTOR_TARGETS, 1):
        for method, estimate in [
            ("sector", results[f"pred_S{i}"]),
            ("last", test[SPLITS[0][i - 1]]),
            ("mean3", test[[cols[i - 1] for cols in SPLITS]].mean(axis=1)),
        ]:
            sector_scores.append(
                {"sector": f"S{i}", "method": method, **measures(test[col], estimate)}
            )
    sector_metrics = pd.DataFrame(sector_scores)
    return sector_metrics


def driver_periods(
    results: pd.DataFrame, calendar: pd.DataFrame, driver_number: int = STUDY.driver_number
) -> pd.DataFrame:
    """Границы периодов зависят от календаря, а не от участия пилота."""
    season = (
        calendar.loc[calendar.year.eq(DATASET.test_year)]
        .sort_values("date_start")
        .reset_index(drop=True)
    )
    parts = np.array_split(np.arange(len(season)), len(STUDY.periods))
    labels = [
        f"{label} ({part[0] + 1}–{part[-1] + 1})" for label, part in zip(STUDY.periods, parts)
    ]
    season["period"] = pd.Categorical(
        np.repeat(labels, [len(part) for part in parts]), categories=labels, ordered=True
    )
    driver_laps = results.loc[results["driver_number"].eq(driver_number)].copy()
    driver_laps = driver_laps.merge(
        season[["session_key", "period"]], on="session_key", how="left", validate="many_to_one"
    )
    if driver_laps.empty or driver_laps["period"].isna().any():
        raise ValueError("Нет кругов пилота или они отсутствуют в календаре 2025 года")

    driver_laps["abs_error_last"] = (driver_laps["last"] - driver_laps[LAP_TARGET]).abs()
    driver_mae = driver_laps.groupby("period", observed=False).agg(
        races=("session_key", "nunique"),
        laps=("target_lap", "size"),
        last=("abs_error_last", "mean"),
        direct=("abs_error_direct", "mean"),
        sector=("abs_error_sector", "mean"),
    )
    return driver_mae
