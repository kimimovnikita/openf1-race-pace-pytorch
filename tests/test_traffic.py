from dataclasses import replace

import pandas as pd
import pytest

from openf1_pace import teams
from openf1_pace.config import LAP_TARGET, LEADERS, OTHERS, STUDY
from openf1_pace.teams import errors_by_lap, group_report, team_by_race
from openf1_pace.traffic import car_features, interval_features, prediction_times


def test_intervals_use_only_recent_reports_and_known_positions(windows, laps):
    times = prediction_times(windows.iloc[:1], laps)
    cutoff = times.cutoff.iloc[0]
    second = pd.Timedelta(seconds=1)
    positions = pd.DataFrame(
        {
            "driver_number": [1, 2, 3, 3],
            "position": [2, 3, 4, 3],
            "date": [cutoff - 20 * second] * 3 + [cutoff + second],
        }
    )
    intervals = pd.DataFrame(
        {
            "driver_number": [1, 1, 1, 2, 3],
            "interval": [7.0, 0.8, 0.1, 1.4, 0.2],
            "date": [
                times.previous.iloc[0],
                cutoff - second,
                cutoff + second,
                cutoff - 10 * second,
                cutoff,
            ],
        }
    )
    features = interval_features(times, intervals, positions).iloc[0]
    assert features.front_gap == 0.8
    assert features.front_change == pytest.approx(0.8 - 5)
    assert features.front_close == 1
    assert features.rear_gap == 1.4

    intervals.loc[intervals.driver_number.eq(2), "date"] -= second
    stale = interval_features(times, intervals, positions).iloc[0]
    assert pd.isna(stale.rear_gap)
    assert stale.rear_missing == 1


def test_car_features_ignore_target_and_preserve_missing_laps(windows):
    target = windows.target_lap.iloc[0]
    telemetry = pd.DataFrame(
        {
            "driver_number": 1,
            "lap_number": [target - 2, target - 1, target],
            "drs_share": [0.2, 0.3, 0.9],
            "drs_openings": [2, 3, 4],
            "full_throttle": [0.6, 0.7, 0.9],
            "brake_share": [0.1, 0.2, 0.3],
            "braking_events": [5, 6, 7],
        }
    )
    features = car_features(windows.iloc[:1], telemetry).iloc[0]
    assert features.drs_openings == 3
    assert features.drs_change == pytest.approx(0.1)
    assert features.throttle_change == pytest.approx(0.1)
    assert features.braking_events == 6
    missing = car_features(windows.iloc[:1], telemetry.drop(index=1)).iloc[0]
    assert pd.isna(missing.drs_share)
    assert pd.isna(missing.drs_change)


def test_team_changes_and_error_contributions():
    predictions = pd.DataFrame(
        {
            "year": 2025,
            "session_key": [1, 1, 2, 2],
            "driver_number": [22, 1, 22, 1],
            "target_lap": 10,
            LAP_TARGET: 90.0,
        }
    )
    for seed in STUDY.seeds:
        predictions[f"sector_base_{seed}"] = 91.0
        predictions[f"sector_traffic_{seed}"] = [91.5, 90.5, 90.5, 90.5]
    rosters = predictions[["session_key", "driver_number"]].copy()
    rosters["team_name"] = ["Racing Bulls", "Red Bull Racing", "Red Bull Racing", "Red Bull Racing"]
    laps = errors_by_lap(predictions, rosters)
    assert laps.group.tolist() == [OTHERS, LEADERS, LEADERS, LEADERS]
    groups = group_report(laps, "group")
    assert groups.contribution_ms.sum() == pytest.approx(750)
    assert groups.loc[OTHERS, "without_ms"] == pytest.approx(250)
    assert groups.loc[OTHERS, "over_1s"] == 100
    calendar = pd.DataFrame({"session_key": [0, 1, 2], "circuit_short_name": ["A", "B", "C"]})
    assert team_by_race(laps, calendar).index.tolist() == [1, 2]


def test_team_report_uses_configured_thresholds(monkeypatch, windows):
    monkeypatch.setattr(teams, "STUDY", replace(STUDY, error_limit_s=0.25))
    monkeypatch.setattr(teams, "TEAMS", replace(teams.TEAMS, large_error_s=1.5))
    monkeypatch.setattr(teams, "TRAFFIC", replace(teams.TRAFFIC, close_s=0.75))
    predictions = windows.iloc[:2].copy()
    predictions[LAP_TARGET] = 90.0
    for seed in STUDY.seeds:
        predictions[f"sector_base_{seed}"] = 91.0
        predictions[f"sector_traffic_{seed}"] = [90.25, 91.5]
    rosters = predictions[["session_key", "driver_number"]].drop_duplicates()
    rosters["team_name"] = "Ferrari"
    laps = errors_by_lap(predictions, rosters)
    assert laps["within_025s"].tolist() == [1, 0]
    assert laps["over_1_5s"].tolist() == [0, 0]

    features = predictions.assign(
        front_gap=[0.75, 0.9], rear_gap=2.0, front_close=[1, 0], rear_close=0
    )
    context = teams.add_team_context(laps, features, predictions.assign(last=90.0))
    assert context.traffic_state.tolist() == [
        "До 0,75 с хотя бы с одной стороны",
        "Оба интервала больше 0,75 с",
    ]
