"""Восстанавливаю заезды на пит, выезды и возраст шин, обрабатываю время круга."""

import pandas as pd

from .config import TIMES


def lap_times(laps: pd.DataFrame) -> pd.DataFrame:
    keys = ["driver_number", "lap_number"]
    cols = [*keys, "date_start", "is_pit_out_lap", *TIMES]
    data = laps[cols].drop_duplicates().dropna(subset=keys).copy()
    data = data[~data.duplicated(keys, keep=False)].sort_values(keys).reset_index(drop=True)
    data["date_start"] = pd.to_datetime(
        data["date_start"], format="mixed", utc=True, errors="coerce"
    )
    for col in TIMES:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    valid_times = data.loc[
        data["lap_duration"].gt(0) & data["lap_duration"].lt(float("inf")), "lap_duration"
    ]
    duration = pd.to_timedelta(valid_times, unit="s").reindex(data.index)
    data["date_end"] = data["date_start"] + duration

    #если время пропущено, для разметки беру начало следующего круга, если он идёт подряд
    by_driver = data.groupby("driver_number")
    next_start = by_driver["date_start"].shift(-1)
    adjacent = by_driver["lap_number"].shift(-1).eq(data["lap_number"] + 1)
    data["date_end"] = data["date_end"].fillna(next_start.where(adjacent))

    return data


def mark_pits(frame: pd.DataFrame, pit: pd.DataFrame) -> pd.DataFrame:
    """Если пропущен заезд, восстанавливаем его по следующему кругу выезда."""
    data = frame.copy()
    keys = ["driver_number", "lap_number"]
    visits = pit[keys].dropna().copy() if not pit.empty else pd.DataFrame(columns=keys)
    exits = data.loc[data["is_pit_out_lap"].eq(True), keys]

    prior = exits.assign(lap_number=exits["lap_number"] - 1)
    entries = pd.concat([visits, prior], ignore_index=True).drop_duplicates()
    index = pd.MultiIndex.from_frame(data[keys])
    data["pit_in"] = index.isin(pd.MultiIndex.from_frame(entries))

    after_visit = visits.assign(lap_number=visits["lap_number"] + 1)
    data["pit_out"] = data["is_pit_out_lap"].eq(True) | index.isin(
        pd.MultiIndex.from_frame(after_visit)
    )

    return data


def tyre_history(stints: pd.DataFrame) -> pd.DataFrame:
    """Выгрузка даёт возраст на старте отрезка, для прогноза нужен возраст на финише."""
    keys = ["driver_number", "lap_number"]
    tyre_rows = []
    for stint in stints.drop_duplicates().itertuples(index=False):
        if pd.isna(stint.lap_start) or pd.isna(stint.lap_end):
            continue
        for lap in range(int(stint.lap_start), int(stint.lap_end) + 1):
            #на старте отрезка возраст шин ещё не учитывает первый круг, поэтому прибавляю 1
            age = (
                stint.tyre_age_at_start + lap - stint.lap_start + 1
                if pd.notna(stint.tyre_age_at_start)
                else None
            )
            tyre_rows.append((stint.driver_number, lap, stint.stint_number, stint.compound, age))
    tyres = pd.DataFrame(
        tyre_rows, columns=[*keys, "stint_number", "compound", "tyre_age_at_finish"]
    )
    tyres = tyres.drop_duplicates()
    tyres = tyres[~tyres.duplicated(keys, keep=False)]
    return tyres


def prepare_laps(laps: pd.DataFrame, pit: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    data = mark_pits(lap_times(laps), pit)
    return data.merge(
        tyre_history(stints), on=["driver_number", "lap_number"], how="left", validate="one_to_one"
    )
