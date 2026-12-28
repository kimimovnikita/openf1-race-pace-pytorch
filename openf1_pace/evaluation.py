"""Тест моделей и расчёт ошибок на трёх отрезках сезона."""

import numpy as np
import pandas as pd

from .config import CONTEXT, INPUTS, KEY, LAP_TARGET, LAPS, METHODS, SECTOR_TARGETS, SPLITS
from .features import encode
from .model import predict
from .training import Models


def measures(y, p):  # вычисление показателей качества прогнозирования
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


def forecast(inputs, fitted: Models):  # собирает прогнозы всех 5 способов в 1 таблицу
    models, encoders, beta = fitted.networks, fitted.encoders, fitted.linear
    # прямая модель MLP
    direct = predict(models["direct"], inputs, "direct", encoders["direct"]).ravel()
    # модель MLP по секторам
    sector = predict(models["sector"], inputs, "sector", encoders["sector"])
    last = inputs[LAPS[0]].to_numpy()  # повтор последнего круга
    # линейная регрессия
    linear = last + beta[0] + encode(inputs, "direct", encoders["direct"]) @ beta[1:]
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


def evaluate(frame, fitted: Models):  # объединяет все
    preds = forecast(frame[INPUTS], fitted)
    if not preds.index.equals(frame.index):
        raise ValueError("Порядок прогнозов отличается от порядка примеров")
    # итоговая таблица с результатами
    results = frame[KEY + CONTEXT + [LAP_TARGET] + SECTOR_TARGETS].join(preds)
    scores = pd.DataFrame({name: measures(frame[LAP_TARGET], preds[name]) for name in METHODS}).T
    scores["gain_vs_last_pct"] = 100 * (1 - scores.MAE_s / scores.loc["last", "MAE_s"])
    for mode in ("direct", "sector"):
        results[f"abs_error_{mode}"] = (results[mode] - results[LAP_TARGET]).abs()
    return results, scores.sort_values("MAE_s")


def score_sectors(test, results):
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


def driver_periods(results, calendar, driver_number=1):
    """MAE Макса Ферстаппена по трём частям 2025 года. Все подходящие круги равноправны."""
    season = calendar.loc[calendar.year.eq(2025)].sort_values("date_start").reset_index(drop=True)
    # порядок этапов беру из календаря, т.к. session_key не идет по порядку
    season["round_no"] = season.index + 1
    season["period"] = pd.cut(
        season["round_no"],
        bins=[0, 8, 16, 24],
        labels=["Начало (1–8)", "Середина (9–16)", "Конец (17–24)"],
    )

    # сначала разделил сезон, потом отобрал круги пилота, чтобы пропущенные гонки не сдвинули границы
    driver_laps = results.loc[results["driver_number"].eq(driver_number)].copy()
    driver_laps = driver_laps.merge(
        season[["session_key", "period"]], on="session_key", how="left", validate="many_to_one"
    )
    if driver_laps.empty or driver_laps["period"].isna().any():
        raise ValueError("Нет кругов пилота или они отсутствуют в календаре 2025 года")

    # по обеим сетям абсолютные ошибки уже есть в results
    # для прогноза по последнему кругу ошибка равна разнице между соседними кругами по модулю
    driver_laps["abs_error_last"] = (driver_laps["last"] - driver_laps[LAP_TARGET]).abs()
    driver_mae = driver_laps.groupby("period", observed=False).agg(
        races=("session_key", "nunique"),
        laps=("target_lap", "size"),
        last=("abs_error_last", "mean"),
        direct=("abs_error_direct", "mean"),
        sector=("abs_error_sector", "mean"),
    )
    return driver_mae
