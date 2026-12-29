"""Чтение выгрузок OpenF1 с интервалами, позициями и замерами по кругам."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from .config import DATASET, TEAM_KEY, TEAMS


@dataclass(frozen=True)
class RaceTelemetry:
    intervals: pd.DataFrame
    positions: pd.DataFrame
    cars: pd.DataFrame


def check_file(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Файл отличается от исходной выгрузки. Проверьте {path}.")


def read_table(archive: ZipFile, name: str, session: int) -> pd.DataFrame:
    filename = f"{name}_{session}.csv.gz"
    with archive.open(filename) as stream:
        table = pd.read_csv(stream, compression="gzip", low_memory=False)
    if table.empty or not table.session_key.eq(session).all():
        raise ValueError(f"Проверьте данные сессии в {filename}")
    if "date" in table:
        table["date"] = pd.to_datetime(table.date, utc=True, format="mixed")
    return table


def load_telemetry(path: Path, calendar: pd.DataFrame) -> dict[int, RaceTelemetry]:
    """В архиве для каждой гонки есть интервалы, позиции и телеметрия по кругам."""
    check_file(path, DATASET.traffic_sha256)
    with ZipFile(path) as archive:
        return {
            session: RaceTelemetry(
                intervals=read_table(archive, "intervals", session),
                positions=read_table(archive, "positions", session),
                cars=read_table(archive, "telemetry", session),
            )
            for session in calendar.session_key
        }


def load_teams(path: Path, calendar: pd.DataFrame) -> pd.DataFrame:
    check_file(path, TEAMS.roster_sha256)
    rosters = pd.read_csv(path)
    sessions = calendar.loc[calendar.year.eq(DATASET.test_year), "session_key"]
    if set(rosters.session_key) != set(sessions) or rosters.duplicated(TEAM_KEY).any():
        raise ValueError("Проверьте составы команд по гонкам")
    return rosters
