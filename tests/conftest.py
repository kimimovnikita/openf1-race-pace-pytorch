from types import SimpleNamespace

import pandas as pd
import pytest

from openf1_pace.data import make_examples
from openf1_pace.laps import prepare_laps


@pytest.fixture
def race():
    return SimpleNamespace(year=2025, session_key=10, circuit_key=4)


@pytest.fixture
def laps():
    return pd.DataFrame(
        {
            "driver_number": 1,
            "lap_number": range(2, 10),
            "date_start": pd.date_range("2025-03-16 05:00", periods=8, freq="90s", tz="UTC"),
            "lap_duration": 90.0,
            "duration_sector_1": 29.0,
            "duration_sector_2": 30.0,
            "duration_sector_3": 31.0,
            "is_pit_out_lap": False,
        }
    )


@pytest.fixture
def stints():
    return pd.DataFrame(
        [
            dict(
                driver_number=1,
                lap_start=2,
                lap_end=9,
                stint_number=1,
                compound="MEDIUM",
                tyre_age_at_start=1,
            )
        ]
    )


@pytest.fixture
def prepared(laps, stints):
    return prepare_laps(laps, pd.DataFrame(), stints).assign(neutralised=False, restart=False)


@pytest.fixture
def windows(prepared, race):
    return make_examples(prepared, race)[0]
