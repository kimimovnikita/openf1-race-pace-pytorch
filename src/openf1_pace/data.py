"""Чтение исходных данных и сбор примеров из четырёх последовательных кругов."""

import hashlib
import io
from pathlib import Path
from typing import Protocol

import pandas as pd

from .config import (
    CONTEXT,
    DATASET,
    KEY,
    LAGS,
    LAP_TARGET,
    LAPS,
    SEASONS,
    SECTOR_HISTORY,
    SECTOR_TARGETS,
    SECTORS,
    TIMES,
)
from .laps import prepare_laps
from .race_control import mark_control

RaceTables = dict[str, pd.DataFrame]
RawData = dict[int, RaceTables]


class Race(Protocol):
    year: int
    session_key: int
    circuit_key: int


def load_bundle(source: Path) -> tuple[RawData, pd.DataFrame]:
    """Проверяет снимок данных до чтения pickle и сортирует календарь."""
    content = source.read_bytes()
    if hashlib.sha256(content).hexdigest() != DATASET.sha256:
        raise ValueError(f"Файл отличается от исходной выгрузки. Проверьте {source}.")
    bundle = pd.read_pickle(io.BytesIO(content))
    raw = bundle["raw"]
    calendar = bundle["races"].copy()

    calendar = calendar[calendar["year"].isin(SEASONS) & calendar["session_name"].eq("Race")]
    calendar = (
        calendar[~calendar["is_cancelled"].eq(True)]
        .sort_values("date_start")
        .reset_index(drop=True)
    )
    if not calendar.session_key.is_unique or calendar.groupby("year").size().to_dict() != dict(
        DATASET.race_counts
    ):
        raise ValueError("Календарь не совпадает с составом исходного датасета")
    if not set(calendar.session_key).issubset(raw):
        raise ValueError("Есть гонки без исходных данных")
    return raw, calendar


def raw_summary(raw: RawData, calendar: pd.DataFrame) -> pd.DataFrame:
    coverage = []
    for race in calendar.itertuples(index=False):
        tables = raw[race.session_key]
        for key in ["laps", "pit", "stints", "race_control"]:
            table = tables[key]
            if table.empty:
                if key != "pit":
                    raise ValueError(f"{race.session_key}: пустая таблица {key}")
            else:
                if not table["session_key"].eq(race.session_key).all():
                    raise ValueError(f"{race.session_key}: неверная сессия в {key}")
        laps = tables["laps"]
        coverage.append(
            {
                "year": race.year,
                "session_key": race.session_key,
                "circuit": race.circuit_short_name,
                "laps": len(laps),
                "pit": len(tables["pit"]),
                "stints": len(tables["stints"]),
                "messages": len(tables["race_control"]),
                "missing_time": laps.lap_duration.isna().sum(),
                "missing_sector": laps[SECTORS].isna().any(axis=1).sum(),
                "duplicate_keys": laps.duplicated(
                    ["driver_number", "lap_number"], keep=False
                ).sum(),
            }
        )
    return pd.DataFrame(coverage)


def normal_laps(data: pd.DataFrame) -> pd.Series:
    times_ok = data[TIMES].gt(0).all(axis=1) & data[TIMES].lt(float("inf")).all(axis=1)
    tyre_ok = (
        data["stint_number"].notna()
        & data["compound"].notna()
        & ~data["compound"].isin(["UNKNOWN", "TEST_UNKNOWN", ""])
        & data["tyre_age_at_finish"].ge(1)
    )
    return (
        data["lap_number"].gt(1)
        & data["date_start"].notna()
        & data["date_end"].notna()
        & data["is_pit_out_lap"].notna()
        & ~data[["pit_in", "pit_out", "neutralised", "restart"]].any(axis=1)
        & times_ok
        & tyre_ok
    )


def make_examples(
    data: pd.DataFrame, race: Race, *, require_normal_target: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Собираю историю одного пилота на одном комплекте шин.

    Для основной выборки проверяю ещё и четвёртый круг. Для расширенной оценки
    достаточно знать его время, чтобы посчитать ошибку.
    """
    data = data.sort_values(["driver_number", "lap_number"]).copy()
    data["normal"] = normal_laps(data)
    by_driver = data.groupby("driver_number", sort=False)

    rows = data[["driver_number", "lap_number"]].rename(columns={"lap_number": "target_lap"}).copy()
    rows["year"] = race.year
    rows["session_key"] = race.session_key
    rows["circuit_key"] = race.circuit_key
    #для прогноза 12-го круга беру возраст шин на конец 11-го
    rows["last_lap"] = by_driver["lap_number"].shift()
    rows["compound"] = by_driver["compound"].shift()
    rows["tyre_age_at_finish"] = by_driver["tyre_age_at_finish"].shift()
    last_stint = by_driver["stint_number"].shift()
    if require_normal_target:
        keep = data["normal"] & data["stint_number"].eq(last_stint)
    else:
        keep = data["lap_duration"].gt(0) & data["lap_duration"].lt(float("inf"))
    for lag in LAGS:
        keep &= by_driver["normal"].shift(lag).eq(True)
        keep &= by_driver["lap_number"].shift(lag).eq(data["lap_number"] - lag)
        #после пита состав может остаться тем же, поэтому сравниваю номера отрезков
        keep &= by_driver["stint_number"].shift(lag).eq(last_stint)
        for col in TIMES:
            rows[f"{col}_prev{lag}"] = by_driver[col].shift(lag)
    for col in TIMES:
        rows[f"target_{col}"] = data[col]
    rows = rows.loc[keep].reset_index(drop=True)
    return rows, data


def collect_examples(
    raw: RawData, calendar: pd.DataFrame, *, require_normal_target: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Собираю примеры для всех пилотов. Отдельно оставляю статистику и флаги кругов."""
    all_rows, race_log, lap_flags = [], [], []

    for race in calendar.itertuples(index=False):
        tables = raw[race.session_key]
        joined = prepare_laps(tables["laps"], tables["pit"], tables["stints"])
        marked = mark_control(joined, tables["race_control"])
        rows, labelled = make_examples(marked, race, require_normal_target=require_normal_target)
        all_rows.append(rows)
        flags = labelled[
            [
                "driver_number",
                "lap_number",
                "pit_in",
                "pit_out",
                "neutralised",
                "restart",
                "normal",
                "stint_number",
                "compound",
            ]
        ].copy()
        flags.insert(0, "session_key", race.session_key)
        flags.insert(0, "year", race.year)
        lap_flags.append(flags)
        race_log.append(
            {
                "year": race.year,
                "session_key": race.session_key,
                "circuit": race.circuit_short_name,
                "status": "ok" if len(rows) else "no_windows",
                "laps": len(labelled),
                "normal_laps": int(labelled.normal.sum()),
                "examples": len(rows),
            }
        )
    examples = pd.concat(all_rows, ignore_index=True)
    coverage = pd.DataFrame(race_log)
    if examples.duplicated(KEY).any() or len(examples) != coverage["examples"].sum():
        raise ValueError("Нарушена уникальность или количество обучающих примеров")
    return examples, coverage, pd.concat(lap_flags, ignore_index=True)


def feature_tables(examples: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Два набора признаков для одних и тех же целевых кругов."""
    laps = examples[KEY + CONTEXT + LAPS + [LAP_TARGET]].copy()
    sectors = examples[KEY + CONTEXT + SECTOR_HISTORY + SECTOR_TARGETS].copy()
    return laps, sectors
