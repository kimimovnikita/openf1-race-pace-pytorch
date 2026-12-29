"""Ошибки сети по командам, пилотам и ситуациям с трафиком."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .analysis import mean_absolute_errors
from .config import KEY, LAP_TARGET, LEADERS, OTHERS, STUDY, TEAM_KEY, TEAMS, TRAFFIC


def errors_by_lap(predictions: pd.DataFrame, rosters: pd.DataFrame) -> pd.DataFrame:
    """Для каждого круга считаю среднюю абсолютную ошибку по пяти запускам."""
    #после объединения индекс начинается с нуля, поэтому выравниваю индексы
    predictions = predictions.reset_index(drop=True)
    frame = predictions[KEY + [LAP_TARGET]].merge(
        rosters, on=TEAM_KEY, how="left", validate="many_to_one"
    )
    if frame.team_name.isna().any() or frame.duplicated(KEY).any():
        raise ValueError("Не удалось однозначно определить команду")
    pd.testing.assert_frame_equal(frame[KEY], predictions[KEY])
    frame["group"] = np.where(frame.team_name.isin(TEAMS.leaders), LEADERS, OTHERS)
    for variant in ("base", "traffic"):
        frame[variant] = mean_absolute_errors(predictions, "sector", variant)

    #если сначала усреднить ошибки, часть промахов больше секунды потеряется
    columns = [f"sector_traffic_{seed}" for seed in STUDY.seeds]
    errors = predictions[columns].sub(predictions[LAP_TARGET], axis=0).abs()
    frame[TEAMS.over_column] = errors.gt(TEAMS.large_error_s).mean(axis=1)
    frame[STUDY.within_column] = errors.le(STUDY.error_limit_s).mean(axis=1)
    frame["large_error"] = errors.where(errors.gt(TEAMS.large_error_s), 0).mean(axis=1)
    return frame


def group_report(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    """Вклад в MAE равен сумме ошибок команды, делённой на число всех кругов."""
    result = frame.groupby(key).agg(
        laps=(LAP_TARGET, "size"),
        mae_s=("traffic", "mean"),
        base_s=("base", "mean"),
        error_s=("traffic", "sum"),
        **{
            TEAMS.over_column: (TEAMS.over_column, "mean"),
            STUDY.within_column: (STUDY.within_column, "mean"),
        },
        large_error_s=("large_error", "mean"),
    )
    result["laps_pct"] = 100 * result.laps / len(frame)
    result["error_pct"] = 100 * result.error_s / frame.traffic.sum()
    result["contribution_ms"] = 1000 * result.error_s / len(frame)
    result["gain_ms"] = 1000 * (result.base_s - result.mae_s)
    #при исключении команды меняется и сумма ошибок, и число кругов
    without = (frame.traffic.sum() - result.error_s) / (len(frame) - result.laps)
    result["without_ms"] = 1000 * (frame.traffic.mean() - without)
    result[TEAMS.over_column] *= 100
    result[STUDY.within_column] *= 100
    return result.sort_values("mae_s", ascending=False)


def add_team_context(
    frame: pd.DataFrame, features: pd.DataFrame, reference: pd.DataFrame
) -> pd.DataFrame:
    """Сверяю ключи перед добавлением интервалов и прогноза по последнему кругу."""
    features = features.reset_index(drop=True)
    reference = reference.reset_index(drop=True)
    for table in (features, reference):
        pd.testing.assert_frame_equal(frame[KEY], table[KEY])
    np.testing.assert_allclose(frame[LAP_TARGET], reference[LAP_TARGET])
    result = frame.copy()
    result["last"] = (reference["last"] - reference[LAP_TARGET]).abs()
    #если один интервал неизвестен, а второй в пределах порога, считаю, что рядом есть соперник
    close = features.front_close.eq(1) | features.rear_close.eq(1)
    known = features.front_gap.notna() & features.rear_gap.notna()
    limit = str(TRAFFIC.close_s).removesuffix(".0").replace(".", ",")
    result["traffic_state"] = np.select(
        [close, known],
        [f"До {limit} с хотя бы с одной стороны", f"Оба интервала больше {limit} с"],
        default="Нет одного из интервалов",
    )
    return result


def team_by_race(frame: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    races = frame.groupby(["session_key", "group"]).traffic.mean().unstack()
    races = calendar.set_index("session_key")[["circuit_short_name"]].join(races, how="inner")
    races["gap_ms"] = 1000 * (races[OTHERS] - races[LEADERS])
    return races


def by_traffic(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby(["traffic_state", "group"]).agg(
        laps=(LAP_TARGET, "size"), mae_s=("traffic", "mean")
    )


def weighted_difference(frame: pd.DataFrame) -> float:
    """Одинаковый вес каждой комбинации гонки и трафика для обеих групп."""
    cells = frame.groupby(["session_key", "traffic_state", "group"]).traffic.agg(["mean", "size"])
    cells = cells.unstack("group").dropna()
    #если у лидеров 20 кругов в трафике, а у остальных 40, вес разницы равен 60
    weights = cells["size"].sum(axis=1)
    differences = cells["mean"][OTHERS] - cells["mean"][LEADERS]
    return float(np.average(differences, weights=weights) * 1000)


def compare_seeds(predictions: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    cols = [f"sector_traffic_{seed}" for seed in STUDY.seeds]
    errors = predictions[cols].sub(predictions[LAP_TARGET], axis=0).abs().reset_index(drop=True)
    values = errors.groupby(frame.group).mean().T
    values.index = pd.Index(STUDY.seeds, name="seed")
    values["gap_ms"] = (values[OTHERS] - values[LEADERS]) * 1000
    return values


@dataclass
class TeamReport:
    groups: pd.DataFrame
    teams: pd.DataFrame
    drivers: pd.DataFrame
    races: pd.DataFrame
    traffic: pd.DataFrame
    seeds: pd.DataFrame
    comparison: pd.DataFrame
    adjusted_gap_ms: float
    team_groups: pd.Series


def compare_groups(frame: pd.DataFrame) -> pd.DataFrame:
    comparison = frame.groupby("group")[["last", "base", "traffic"]].mean()
    comparison["gain_vs_last_pct"] = 100 * (1 - comparison.traffic / comparison["last"])
    return comparison


def team_report(
    predictions: pd.DataFrame,
    rosters: pd.DataFrame,
    features: pd.DataFrame,
    reference: pd.DataFrame,
    calendar: pd.DataFrame,
) -> TeamReport:
    laps = errors_by_lap(predictions, rosters)
    laps = add_team_context(laps, features, reference)
    groups = group_report(laps, "group")
    teams = group_report(laps, "team_name")
    drivers = laps.groupby(["team_name", "name_acronym"]).agg(
        laps=(LAP_TARGET, "size"), mae_s=("traffic", "mean")
    )
    if not set(TEAMS.leaders).issubset(teams.index):
        raise ValueError("В составе команд отсутствуют лидеры")
    for table in (teams, groups):
        if not np.isclose(table.contribution_ms.sum(), laps.traffic.mean() * 1000):
            raise ValueError("Сумма вкладов не совпала с общей MAE")
    return TeamReport(
        groups=groups,
        teams=teams,
        drivers=drivers,
        races=team_by_race(laps, calendar),
        traffic=by_traffic(laps),
        seeds=compare_seeds(predictions, laps),
        comparison=compare_groups(laps),
        adjusted_gap_ms=weighted_difference(laps),
        team_groups=laps.groupby("team_name")["group"].first(),
    )
