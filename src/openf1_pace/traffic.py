"""Интервалы и телеметрия, доступные к началу прогнозируемого круга."""

import numpy as np
import pandas as pd

from .config import KEY, LAGS, STUDY, TRAFFIC
from .data import RawData
from .telemetry import RaceTelemetry


def prediction_times(frame: pd.DataFrame, laps: pd.DataFrame) -> pd.DataFrame:
    """Для двух соседних прогнозов берём более раннюю из отметок старта и финиша."""
    laps = laps.set_index(["driver_number", "lap_number"])
    starts = pd.to_datetime(laps.date_start, format="mixed", utc=True)
    finishes = starts + pd.to_timedelta(laps.lap_duration, unit="s")
    times = frame[["driver_number"]].copy()
    margin = pd.Timedelta(seconds=STUDY.margin_s)
    for lag, column in enumerate(["cutoff", "previous"]):
        keys = pd.MultiIndex.from_arrays([frame.driver_number, frame.target_lap - lag])
        prior = pd.MultiIndex.from_arrays([frame.driver_number, frame.target_lap - lag - 1])
        #для прогноза 12-го круга сравниваю его начало с финишем 11-го
        #для изменения интервала нужен такой же срез на круг раньше
        start = starts.reindex(keys).array
        end = finishes.reindex(prior).array
        times[column] = pd.Series(start, index=frame.index).where(start <= end, end) - margin
    if not times.cutoff.gt(times.previous).all():
        raise ValueError("Нарушен порядок кругов")
    return times


def latest_at(
    times: pd.DataFrame, reports: pd.DataFrame, max_age: pd.Timedelta | None = None
) -> pd.DataFrame:
    """Выбирает последнюю запись пилота, доступную на момент time."""
    #если прогноз делаю в 12:00:00, замер в 12:00:01 ещё недоступен
    ordered = times.rename_axis("row").reset_index().sort_values("time")
    matched = pd.merge_asof(
        ordered,
        reports.sort_values("date", kind="stable"),
        left_on="time",
        right_on="date",
        by="driver_number",
        direction="backward",
        tolerance=max_age,
    )
    if matched.date.gt(matched.time).any():
        raise ValueError("В выборку попало будущее измерение")
    return matched.set_index("row").reindex(times.index)


def following_driver(times: pd.DataFrame, positions: pd.DataFrame) -> pd.Series:
    """Находим следующего пилота в классификации на момент прогноза."""
    #позиция меняется только при смене места, поэтому запись может быть старше 10 с
    roster = pd.DataFrame(index=times.index)
    for driver in positions.driver_number.unique():
        lookup = times.assign(driver_number=driver)
        roster[driver] = latest_at(lookup, positions)["position"]
    own = latest_at(times, positions)["position"]
    behind = roster.eq(own + 1, axis=0)
    #если на одном месте числятся два пилота, оставляю пропуск
    unique = behind.sum(axis=1).eq(1) & roster.eq(own, axis=0).sum(axis=1).eq(1)
    return behind.idxmax(axis=1).where(unique)


def gaps_at(times: pd.DataFrame, intervals: pd.DataFrame, positions: pd.DataFrame) -> pd.DataFrame:
    max_age = pd.Timedelta(seconds=TRAFFIC.max_age_s)
    front = latest_at(times, intervals, max_age)["interval"]
    follower = following_driver(times, positions)
    rear = pd.Series(np.nan, index=times.index)
    known = follower.notna()
    if known.any():
        lookup = times.loc[known].assign(driver_number=follower.loc[known].astype(int))
        rear.loc[known] = latest_at(lookup, intervals, max_age)["interval"]
    return pd.DataFrame({"front": front, "rear": rear}, index=times.index)


def interval_features(
    times: pd.DataFrame, intervals: pd.DataFrame, positions: pd.DataFrame
) -> pd.DataFrame:
    gap = pd.to_numeric(intervals.interval, errors="coerce")
    #у лидера интервал может быть пустым, у кругового указан в кругах
    intervals = intervals.assign(interval=gap.where(gap.gt(0)))
    current = times[["driver_number", "cutoff"]].rename(columns={"cutoff": "time"})
    previous = times[["driver_number", "previous"]].rename(columns={"previous": "time"})
    now = gaps_at(current, intervals, positions)
    prior = gaps_at(previous, intervals, positions)
    output = pd.DataFrame(index=times.index)
    for side in ["front", "rear"]:
        limited = now[side].clip(upper=TRAFFIC.gap_cap_s)
        output[f"{side}_gap"] = limited
        output[f"{side}_change"] = limited - prior[side].clip(upper=TRAFFIC.gap_cap_s)
        output[f"{side}_close"] = now[side].le(TRAFFIC.close_s).astype(float)
        output[f"{side}_missing"] = now[side].isna().astype(float)
    return output


def car_features(frame: pd.DataFrame, telemetry: pd.DataFrame) -> pd.DataFrame:
    """Значения с предыдущего круга и изменения относительно предпоследнего."""
    fields = ["drs_share", "drs_openings", "full_throttle", "brake_share", "braking_events"]
    measurements = telemetry.set_index(["driver_number", "lap_number"])[fields]
    if not measurements.index.is_unique:
        raise ValueError("Повторные записи телеметрии")
    previous = []
    #если замер пропущен, сдвиг по строкам даст другой круг, поэтому беру номер круга
    for lag in LAGS[:2]:
        keys = pd.MultiIndex.from_arrays([frame.driver_number, frame.target_lap - lag])
        previous.append(measurements.reindex(keys).set_axis(frame.index))
    latest, earlier = previous
    latest["drs_change"] = latest.drs_share - earlier.drs_share
    latest["throttle_change"] = latest.full_throttle - earlier.full_throttle
    latest["brake_change"] = latest.brake_share - earlier.brake_share
    return latest


def race_context(frame: pd.DataFrame, laps: pd.DataFrame, telemetry: RaceTelemetry) -> pd.DataFrame:
    times = prediction_times(frame, laps)
    traffic = interval_features(times, telemetry.intervals, telemetry.positions)
    return traffic.join(car_features(frame, telemetry.cars))


def add_traffic(
    data: pd.DataFrame, raw: RawData, telemetry: dict[int, RaceTelemetry]
) -> pd.DataFrame:
    """Добавляет признаки к уже отобранным примерам, сохраняя состав выборки."""
    context = pd.concat(
        [
            race_context(frame, raw[session]["laps"], telemetry[session])
            for session, frame in data.groupby("session_key")
        ]
    )
    if not context.index.is_unique or len(context) != len(data):
        raise ValueError("Нарушено соответствие примеров и телеметрии")
    result = data.join(context)
    pd.testing.assert_frame_equal(data[KEY], result[KEY])
    return result


def traffic_coverage(frame: pd.DataFrame) -> pd.DataFrame:
    fields = ["front_gap", "rear_gap", "drs_share", "full_throttle", "brake_share"]
    return frame.groupby("year")[fields].agg(lambda column: 100 * column.notna().mean())
