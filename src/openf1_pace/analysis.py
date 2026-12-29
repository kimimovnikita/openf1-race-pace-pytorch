"""Проверка результатов на разных трассах и при разном разбросе времени кругов."""

import numpy as np
import pandas as pd

from .config import LAP_TARGET, MODELS, MODES, NAMES, SPEED_POINTS, STUDY, VARIANTS, Mode
from .features import Splits


def mean_absolute_errors(predictions: pd.DataFrame, mode: Mode, variant: str) -> pd.Series:
    """Для каждого круга сначала считаем абсолютную ошибку, затем усредняем по seed."""
    cols = [f"{mode}_{variant}_{seed}" for seed in STUDY.seeds]
    return predictions[cols].sub(predictions[LAP_TARGET], axis=0).abs().mean(axis=1)


def stability_groups(parts: Splits, predictions: pd.DataFrame) -> pd.DataFrame:
    low, high = parts.dev["lap_std"].quantile([1 / 3, 2 / 3])
    groups = pd.cut(
        predictions["lap_std"],
        [-np.inf, low, high, np.inf],
        labels=["Низкий", "Средний", "Высокий"],
    ).rename("spread")
    values = pd.DataFrame(index=predictions.index)
    for mode in MODES:
        for variant in ("base", "stability"):
            values[f"{mode}_{variant}"] = mean_absolute_errors(predictions, mode, variant)
    result = values.groupby(groups, observed=True).mean()
    result.insert(0, "laps", groups.value_counts(sort=False))
    return result


def scores_by_race(predictions: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    races = []
    for mode in MODES:
        baseline = mean_absolute_errors(predictions, mode, "base")
        for variant in VARIANTS:
            error = mean_absolute_errors(predictions, mode, variant)
            group = pd.DataFrame(
                {"base_s": baseline, "variant_s": error, "gain_ms": 1000 * (baseline - error)}
            )
            group = group.groupby(predictions["session_key"]).mean().reset_index()
            group["mode"], group["variant"] = mode, variant
            races.append(group)
    return pd.concat(races, ignore_index=True).merge(
        calendar[["session_key", "circuit_short_name"]], on="session_key", validate="many_to_one"
    )


def speed_by_track(test: pd.DataFrame, race_scores: pd.DataFrame) -> pd.DataFrame:
    missing = test[SPEED_POINTS].isna().groupby(test["session_key"]).mean().mul(100)
    missing["laps"] = test.groupby("session_key").size()
    scores = race_scores[race_scores["variant"].eq("speed")]
    gains = scores.pivot(index="session_key", columns="mode", values="gain_ms")
    tracks = scores.drop_duplicates("session_key").set_index("session_key")["circuit_short_name"]
    per_track = missing.join(gains.add_prefix("gain_").add_suffix("_ms")).join(tracks)
    return per_track.set_index("circuit_short_name").sort_values("gain_sector_ms")


def speed_sensitivity(predictions: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Дополнительный срез после оценки на всех гонках. Обучение и отбор не меняются."""
    tracks = calendar.set_index("session_key")["circuit_short_name"]
    special = predictions["session_key"].map(tracks).eq(STUDY.missing_speed_track)
    n = predictions.session_key.nunique()
    rows = []
    for mode in MODES:
        baseline = mean_absolute_errors(predictions, mode, "base")
        for variant in ("speed", "all"):
            gain = 1000 * (baseline - mean_absolute_errors(predictions, mode, variant))
            rows.append(
                {
                    "Сеть": MODELS[mode],
                    "Признаки": NAMES[variant],
                    f"Все {n} этапа": gain.mean(),
                    "Лас-Вегас": gain[special].mean(),
                    f"Остальные {n - 1}": gain[~special].mean(),
                }
            )
    return pd.DataFrame(rows).set_index(["Сеть", "Признаки"])
