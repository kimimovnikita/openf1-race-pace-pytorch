"""Разметка периодов нейтрализации по времени сообщений дирекции гонки."""

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

ControlMode = Literal["RED", "VSC", "SC"]
Period = tuple[pd.Timestamp, pd.Timestamp, ControlMode]
RED_MESSAGES = {"RED FLAG", "SESSION ABORTED", "SESSION SUSPENDED"}
STARTS = {"STANDING START", "ROLLING START"}
RESUMES = {"SESSION STARTED", "SESSION RESUMED", "RACE RESUMED"}
INTERRUPTIONS = RED_MESSAGES | {
    "SESSION ENDED",
    "SAFETY CAR DEPLOYED",
    "VIRTUAL SAFETY CAR DEPLOYED",
}


@dataclass(frozen=True)
class Event:
    time: pd.Timestamp
    message: str
    flag: str
    scope: str
    lap: int | None

    @property
    def global_green(self) -> bool:
        return self.flag == "GREEN" and self.scope == "TRACK" and "PIT" not in self.message

    @property
    def clear(self) -> bool:
        return self.global_green or self.message in {"TRACK CLEAR", "GREEN FLAG", "GREEN LIGHT"}


def prepare_messages(control: pd.DataFrame) -> list[Event]:
    if control.empty:
        raise ValueError("No race control messages")
    times = pd.to_datetime(control["date"], format="mixed", utc=True, errors="coerce")
    if times.isna().any():
        raise ValueError("Race control message has no valid timestamp")
    events = control.assign(date=times).sort_values("date", kind="stable")
    return [
        Event(
            e.date,
            str(e.message).strip().upper(),
            str(e.flag).upper(),
            str(e.scope).upper(),
            int(e.lap_number) if pd.notna(e.lap_number) else None,
        )
        for e in events.itertuples(index=False)
    ]


def deployed(event: Event) -> ControlMode | None:
    message = event.message
    if message in RED_MESSAGES or event.flag == "RED":
        return "RED"
    if "VIRTUAL SAFETY CAR DEPLOYED" in message or message == "VSC DEPLOYED":
        return "VSC"
    if message == "SAFETY CAR DEPLOYED" or message.startswith("SAFETY CAR DEPLOYED -"):
        return "SC"
    return None


def restart_after_red(events: list[Event], index: int) -> bool:
    message = events[index].message
    if message in STARTS:
        return True
    if message not in RESUMES:
        return False
    #если для этой же попытки указан старт, границу ставим по нему.
    for later in events[index + 1 :]:
        if later.message in STARTS:
            return False
        if later.message in INTERRUPTIONS:
            break
    return True


@dataclass
class ControlState:
    mode: ControlMode
    start: pd.Timestamp
    ending: bool = False
    boundary: pd.Timestamp | None = None

    def safety_car_ended(self, event: Event, leader_starts: pd.Series) -> bool:
        if "SAFETY CAR IN THIS LAP" in event.message:
            self.ending = True
            if event.lap is not None:
                #объявление об уходе SC ещё не означает, что гонка возобновилась.
                boundary = leader_starts.get(event.lap + 1)
                if pd.notna(boundary) and boundary > event.time:
                    self.boundary = boundary
            return False
        return (
            event.global_green
            or (self.ending and event.clear)
            or event.message in {"SAFETY CAR WITHDRAWN", "SAFETY CAR ENDED"}
        )

    def vsc_ended(self, event: Event) -> bool:
        if "VIRTUAL SAFETY CAR ENDING" in event.message or event.message == "VSC ENDING":
            self.ending = True
            return False
        return (
            event.global_green
            or (self.ending and event.clear)
            or event.message in {"VSC ENDED", "VIRTUAL SAFETY CAR ENDED"}
        )

    def ends_at(self, events: list[Event], index: int, starts: pd.Series) -> bool:
        if self.mode == "RED":
            return restart_after_red(events, index)
        if self.mode == "SC":
            return self.safety_car_ended(events[index], starts)
        return self.vsc_ended(events[index])


@dataclass
class ControlTimeline:
    """Хранит текущий режим, завершённые периоды и моменты рестартов."""

    active: ControlState | None = None
    periods: list[Period] = field(default_factory=list)
    restarts: list[pd.Timestamp] = field(default_factory=list)

    def finish(self, end: pd.Timestamp, *, resumed: bool) -> None:
        if self.active is None:
            return
        self.periods.append((self.active.start, end, self.active.mode))
        #при смене режима гонка ещё не возобновилась, а после VSC нет отдельного рестарта
        if resumed and self.active.mode != "VSC":
            self.restarts.append(end)
        self.active = None

    def process(self, events: list[Event], index: int, starts: pd.Series) -> None:
        event = events[index]
        #лидер мог пересечь линию старта до следующего сообщения дирекции
        if self.active and self.active.boundary is not None and event.time >= self.active.boundary:
            self.finish(self.active.boundary, resumed=True)

        mode = deployed(event)
        if mode is not None:
            if self.active and self.active.mode == mode:
                return
            self.finish(event.time, resumed=False)
            self.active = ControlState(mode, event.time)
        elif self.active and self.active.ends_at(events, index, starts):
            self.finish(event.time, resumed=True)

    def finish_race(self, race_end: pd.Timestamp) -> None:
        if self.active is None:
            return
        if self.active.boundary is not None:
            self.finish(self.active.boundary, resumed=True)
        else:
            self.finish(max(self.active.start, race_end), resumed=False)


def control_periods(
    control: pd.DataFrame, data: pd.DataFrame
) -> tuple[list[Period], list[pd.Timestamp]]:
    """События с одинаковой отметкой времени обрабатываются в исходном порядке."""
    events = prepare_messages(control)
    race_end = data["date_end"].max()
    if pd.isna(race_end):
        raise ValueError("No lap has a valid end time")
    leader_starts = data.groupby("lap_number")["date_start"].min()
    timeline = ControlTimeline()
    for index in range(len(events)):
        timeline.process(events, index, leader_starts)
    timeline.finish_race(race_end)
    return timeline.periods, timeline.restarts


def mark_control(data: pd.DataFrame, control: pd.DataFrame) -> pd.DataFrame:
    """Помечает пересечения с нейтрализацией и первый полный круг после рестарта."""
    data = data.copy()
    periods, restarts = control_periods(control, data)
    data["neutralised"] = False
    data["restart"] = False
    for start, end, _ in periods:
        overlaps = data["date_start"].lt(end) & data["date_end"].gt(start)
        data.loc[overlaps, "neutralised"] = True
    for t in restarts:
        crosses = data["date_start"].lt(t) & data["date_end"].gt(t)
        data.loc[crosses, "neutralised"] = True
        full_lap = data["lap_number"].gt(1) & data["lap_duration"].gt(0) & ~data["pit_out"]
        candidates = data[data["date_start"].ge(t) & full_lap]
        first = candidates.sort_values("date_start").drop_duplicates("driver_number").index
        data.loc[first, "restart"] = True
    return data
