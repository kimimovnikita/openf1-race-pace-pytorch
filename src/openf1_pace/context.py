"""Дополнительные признаки по завершённым кругам."""

import numpy as np
import pandas as pd

from .config import LAGS, LAPS, PEERS, SPEED, SPEED_POINTS, STABILITY, STUDY
from .data import RaceTables, RawData
from .features import Splits


def speed_features(history: list[pd.DataFrame]) -> pd.DataFrame:
    latest, previous, first = history
    result = pd.DataFrame(index=latest.index)
    for point in SPEED_POINTS:
        earlier = pd.concat([previous[point], first[point]], axis=1)
        result[point] = latest[point]
        result[f"{point}_change"] = latest[point] - earlier.mean(axis=1)
    return result


def stability_features(frame: pd.DataFrame) -> pd.DataFrame:
    times = frame[LAPS].to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "lap_std": times.std(axis=1, ddof=0),
            "mean_abs_change": np.abs(np.diff(times, axis=1)).mean(axis=1),
        },
        index=frame.index,
    )


def field_pace(
    events: pd.DataFrame, drivers: np.ndarray, cutoff: np.ndarray, lap_time: np.ndarray
) -> pd.DataFrame:
    #у лидера уже может быть время 11-го круга, у остальных ещё нет
    values, ages = {}, {}
    for driver, group in events.groupby("driver_number"):
        group = group.sort_values("finish")
        finish = group["finish"].to_numpy()
        index = np.searchsorted(finish, cutoff - STUDY.margin_s, side="right") - 1
        #если пилот ещё не закончил круг, индекс равен -1, такой замер отсекаю
        pos = np.maximum(index, 0)
        age = cutoff - finish[pos]
        keep = (
            (index >= 0)
            & (drivers != driver)
            & group["valid"].to_numpy()[pos]
            & (age <= STUDY.max_age_laps * lap_time)
        )
        if np.any(age[keep] < STUDY.margin_s) or np.any(drivers[keep] == driver):
            raise ValueError("Неверное время финиша соперника или пилот сравнивается с собой")
        values[driver] = np.where(keep, group["lap_duration"].to_numpy()[pos], np.nan)
        ages[driver] = np.where(keep, age, np.nan)

    field = pd.DataFrame(values)
    count = field.count(axis=1)
    return pd.DataFrame(
        {
            "median": field.median(axis=1).where(count >= STUDY.min_peers),
            "count": count,
            "min_age": pd.DataFrame(ages).min(axis=1),
        }
    )


def timing_table(tables: RaceTables) -> pd.DataFrame:
    keys = ["driver_number", "lap_number"]
    laps = tables["laps"].copy()
    if laps.duplicated(keys).any():
        raise ValueError("Неоднозначный замер скорости на круге")
    start = pd.to_datetime(laps["date_start"], utc=True, format="mixed", errors="coerce")
    laps["start"] = (start - start.min()).dt.total_seconds()
    laps["finish"] = laps["start"] + laps["lap_duration"]
    pit = tables["pit"]
    visited = pd.Series(False, index=laps.index)
    if not pit.empty:
        visited = pd.MultiIndex.from_frame(laps[keys]).isin(pd.MultiIndex.from_frame(pit[keys]))
    laps["valid"] = (
        (
            laps["lap_number"].gt(1)
            & ~visited
            & laps["is_pit_out_lap"].eq(False)
            & laps["lap_duration"].gt(0)
        )
        .fillna(False)
        .astype(bool)
    )
    for name in SPEED_POINTS:
        speed = pd.to_numeric(laps[name], errors="coerce")
        laps[name] = speed.where(speed.gt(0))
    return laps.set_index(keys)


def race_features(frame: pd.DataFrame, tables: RaceTables) -> pd.DataFrame:
    laps = timing_table(tables)
    driver = frame["driver_number"].to_numpy()
    target = frame["target_lap"].to_numpy()

    def at(lag: int) -> pd.DataFrame:
        keys = pd.MultiIndex.from_arrays([driver, target - lag], names=laps.index.names)
        return laps.loc[keys].reset_index(drop=True)

    history = [at(lag) for lag in LAGS]
    latest, previous, _ = history
    for block, name in zip(history, LAPS):
        if not np.allclose(
            block["lap_duration"], frame[name], rtol=0, atol=STUDY.history_tolerance_s
        ):
            raise ValueError("Круг не соответствует истории пилота")

    #начало 12-го круга и конец 11-го могут расходиться, беру более раннее время
    now = np.minimum(at(0)["start"].to_numpy(), latest["finish"].to_numpy())
    before = np.minimum(latest["start"].to_numpy(), previous["finish"].to_numpy())
    if not (np.isfinite(now).all() and (now > before).all()):
        raise ValueError("Не удалось восстановить время начала круга")
    events = laps.reset_index().dropna(subset=["finish"])
    current = field_pace(events, driver, now, latest["lap_duration"].to_numpy())
    prior = field_pace(events, driver, before, previous["lap_duration"].to_numpy())

    out = speed_features(history)
    out["field_median"] = current["median"]
    out["field_change"] = current["median"] - prior["median"]
    out["gap_to_field"] = latest["lap_duration"] - current["median"]
    out["rival_count"] = current["count"]
    out["youngest_age_s"] = current["min_age"]
    out.index = frame.index
    return out


def add_features(data: pd.DataFrame, raw: RawData) -> pd.DataFrame:
    extra = pd.concat(
        [
            race_features(part, raw[race_id])
            for race_id, part in data.groupby("session_key", sort=False)
        ]
    ).sort_index()
    if (
        not extra.index.equals(data.index)
        or extra["youngest_age_s"].dropna().lt(STUDY.margin_s).any()
    ):
        raise ValueError("Нарушена привязка замеров ко времени прогноза")
    return data.join(extra).join(stability_features(data))


def feature_coverage(parts: Splits) -> pd.DataFrame:
    return pd.DataFrame(
        {
            name: 100 * part[SPEED + PEERS + STABILITY].notna().mean()
            for name, part in [
                ("train", parts.train),
                ("validation", parts.val),
                ("test", parts.test),
            ]
        }
    )
