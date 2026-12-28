"""Восстанавливаю заезды на пит, выезды и возраст шин, размечаю события на трассе."""

import pandas as pd

from .config import TIMES


def prepare_laps(laps, pit, stints):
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
    # Если время круга пропущено, для разметки событий доступен старт следующего круга.
    by_driver = data.groupby("driver_number")
    next_start = by_driver["date_start"].shift(-1)
    adjacent = by_driver["lap_number"].shift(-1).eq(data["lap_number"] + 1)
    data["date_end"] = data["date_end"].fillna(next_start.where(adjacent))
    # если времени нет и восстановить его нельзя, такой круг потом отфильтрую

    # заезды на пит
    visits = pit[keys].dropna().copy() if not pit.empty else pd.DataFrame(columns=keys)
    exits = data.loc[data["is_pit_out_lap"].eq(True), keys]  # выезды с пита
    # круг выезда - 1 для восстановления pit_in
    prior = exits.assign(lap_number=exits["lap_number"] - 1)
    entries = pd.concat([visits, prior], ignore_index=True).drop_duplicates()
    index = pd.MultiIndex.from_frame(data[keys])  # создание индекса пилот-круг
    data["pit_in"] = index.isin(pd.MultiIndex.from_frame(entries))
    # то же в обратную сторону через pit
    after_visit = visits.assign(lap_number=visits["lap_number"] + 1)
    data["pit_out"] = data["is_pit_out_lap"].eq(True) | index.isin(
        pd.MultiIndex.from_frame(after_visit)
    )

    # восстановление информации о шинах
    tyre_rows = []
    for s in stints.drop_duplicates().itertuples(index=False):
        if pd.isna(s.lap_start) or pd.isna(s.lap_end):
            continue
        for lap in range(int(s.lap_start), int(s.lap_end) + 1):
            age = (
                s.tyre_age_at_start + lap - s.lap_start + 1
                if pd.notna(s.tyre_age_at_start)
                else None
            )
            tyre_rows.append((s.driver_number, lap, s.stint_number, s.compound, age))
    tyres = pd.DataFrame(
        tyre_rows, columns=[*keys, "stint_number", "compound", "tyre_age_at_finish"]
    )
    tyres = tyres.drop_duplicates()
    tyres = tyres[~tyres.duplicated(keys, keep=False)]
    return data.merge(tyres, on=keys, how="left", validate="one_to_one")


# определяет временные промежутки SC, VSC и красных флагов
def control_periods(control, data):
    if control.empty:  # если не получили данных о гонке не значит что там все было хорошо
        raise ValueError("No race control messages")
    events = control.copy()  # копия чтобы ничего не сломать
    # приводит к utc
    events["date"] = pd.to_datetime(events["date"], format="mixed", utc=True, errors="coerce")
    if events["date"].isna().any():  # если есть сообщения без времени
        raise ValueError("Race control message has no valid timestamp")
    events = events.sort_values("date", kind="stable")
    race_end = data["date_end"].max()
    if pd.isna(race_end):  # если ни у 1 круга нет корректного времени конца
        raise ValueError("No lap has a valid end time")

    periods, restarts = [], []
    mode = None
    start = sc_boundary = None
    ending = False
    # время начала каждого круга лидером гонки
    leader_starts = data.groupby("lap_number")["date_start"].min()

    # закрывает событие и переводит переменные в изначальный вид
    def close(t, mark_restart=False):
        nonlocal mode, start, sc_boundary, ending  # изменение области видимости
        periods.append((start, t, mode))
        if mark_restart:
            restarts.append(t)
        mode = start = sc_boundary = None
        ending = False

    ordered = list(events.itertuples(index=False))  # просто список кортежей строк
    for pos, e in enumerate(ordered):
        t = e.date
        msg = str(e.message).strip().upper()
        flag = str(e.flag).upper()
        scope = str(e.scope).upper()
        global_green = flag == "GREEN" and scope == "TRACK" and "PIT" not in msg
        clear = msg in {"TRACK CLEAR", "GREEN FLAG", "GREEN LIGHT"} or global_green
        if sc_boundary is not None and t >= sc_boundary:
            close(sc_boundary, mark_restart=True)

        new_mode = None
        if msg in {"RED FLAG", "SESSION ABORTED", "SESSION SUSPENDED"} or flag == "RED":
            new_mode = "RED"
        elif "VIRTUAL SAFETY CAR DEPLOYED" in msg or msg == "VSC DEPLOYED":
            new_mode = "VSC"
        elif msg == "SAFETY CAR DEPLOYED" or msg.startswith("SAFETY CAR DEPLOYED -"):
            new_mode = "SC"
        if new_mode is not None:
            if mode != new_mode:
                if mode is not None:
                    close(t)  # например вместо VSC вылез SC
                mode, start = new_mode, t
            continue

        if mode == "RED":
            if msg in {"SESSION STARTED", "SESSION RESUMED", "RACE RESUMED"}:
                # Ищем объявление старта именно этой попытки возобновления.
                for later in ordered[pos + 1 :]:
                    action = str(later.message).strip().upper()
                    if action in {"STANDING START", "ROLLING START"}:
                        break
                    if action in {
                        "SESSION ABORTED",
                        "RED FLAG",
                        "SESSION SUSPENDED",
                        "SESSION ENDED",
                        "SAFETY CAR DEPLOYED",
                        "VIRTUAL SAFETY CAR DEPLOYED",
                    }:
                        close(t, mark_restart=True)
                        break
                else:
                    close(t, mark_restart=True)
            elif msg in {"STANDING START", "ROLLING START"}:
                close(t, mark_restart=True)
        elif mode == "SC":
            if "SAFETY CAR IN THIS LAP" in msg:
                ending = True
                if pd.notna(e.lap_number):
                    boundary = leader_starts.get(int(e.lap_number) + 1)
                    if pd.notna(boundary) and boundary > t:
                        sc_boundary = boundary
            elif (
                (ending and clear)
                or global_green
                or msg in {"SAFETY CAR WITHDRAWN", "SAFETY CAR ENDED"}
            ):
                close(t, mark_restart=True)
        elif mode == "VSC":
            if "VIRTUAL SAFETY CAR ENDING" in msg or msg == "VSC ENDING":
                ending = True
            elif (
                (ending and clear)
                or global_green
                or msg in {"VSC ENDED", "VIRTUAL SAFETY CAR ENDED"}
            ):
                close(t)

    if mode == "SC" and sc_boundary is not None:
        close(sc_boundary, mark_restart=True)
    if mode is not None:
        close(max(start, race_end))
    return periods, restarts


def mark_control(data, control):  # создает столбцы neutralised и restart и помечает круги
    data = data.copy()
    periods, restarts = control_periods(control, data)
    data["neutralised"] = False
    data["restart"] = False
    for start, end, _ in periods:
        overlaps = data["date_start"].lt(end) & data["date_end"].gt(start)
        data.loc[overlaps, "neutralised"] = True
    for t in restarts:
        # Круг, внутри которого произошёл рестарт, тоже затронут переходом.
        crosses = data["date_start"].lt(t) & data["date_end"].gt(t)
        data.loc[crosses, "neutralised"] = True
        full_lap = data["lap_number"].gt(1) & data["lap_duration"].gt(0) & ~data["pit_out"]
        candidates = data[data["date_start"].ge(t) & full_lap]
        first = candidates.sort_values("date_start").drop_duplicates("driver_number").index
        data.loc[first, "restart"] = True
    return data
