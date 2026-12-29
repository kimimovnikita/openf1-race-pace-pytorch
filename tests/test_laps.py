import pandas as pd
import pytest

from openf1_pace.cleaning import clean_examples
from openf1_pace.config import INPUTS, LAP_TARGET
from openf1_pace.data import feature_tables, load_bundle, make_examples
from openf1_pace.laps import prepare_laps
from openf1_pace.race_control import control_periods, mark_control


def test_rejects_unknown_file_before_loading(tmp_path):
    path = tmp_path / "other.pkl"
    path.write_bytes(b"not the dataset")
    with pytest.raises(ValueError, match="Файл отличается"):
        load_bundle(path)


def test_pit_in_from_exit_and_tyre_age(laps, stints):
    laps.loc[laps.lap_number.eq(6), "is_pit_out_lap"] = True
    frame = prepare_laps(laps, pd.DataFrame(), stints)
    assert frame.loc[frame.pit_in, "lap_number"].tolist() == [5]
    assert frame.loc[frame.pit_out, "lap_number"].tolist() == [6]
    assert frame.tyre_age_at_finish.tolist() == list(range(2, 10))


def test_safety_car_and_restart(prepared):
    start = prepared.date_start.iloc[0]
    control = pd.DataFrame(
        {
            "date": [start + pd.Timedelta(seconds=100), start + pd.Timedelta(seconds=200)],
            "message": ["SAFETY CAR DEPLOYED", "SAFETY CAR IN THIS LAP"],
            "lap_number": [3, 4],
            "flag": None,
            "scope": "TRACK",
        }
    )
    marked = mark_control(prepared, control)
    assert marked.loc[marked.neutralised, "lap_number"].tolist() == [3, 4]
    assert marked.loc[marked.restart, "lap_number"].tolist() == [5]
    with pytest.raises(ValueError, match="No race control"):
        control_periods(pd.DataFrame(), prepared)


def test_examples_require_consecutive_laps_in_one_stint(prepared, race, windows):
    assert windows.target_lap.tolist() == [5, 6, 7, 8, 9]
    assert windows.last_lap.tolist() == [4, 5, 6, 7, 8]
    prepared.loc[prepared.lap_number.ge(6), "stint_number"] = 2
    assert make_examples(prepared, race)[0].target_lap.tolist() == [5, 9]
    assert make_examples(prepared[prepared.lap_number.ne(7)], race)[0].target_lap.tolist() == [5]


def test_history_only_keeps_pit_target_but_excludes_it_from_history(prepared, race, windows):
    target = prepared.lap_number.eq(5)
    prepared.loc[target, "pit_in"] = True
    prepared.loc[target, "lap_duration"] = 115.0
    prepared.loc[target, "duration_sector_3"] = float("nan")
    prepared.loc[target, "stint_number"] = 2
    normal, _ = make_examples(prepared, race)
    expanded, _ = make_examples(prepared, race, require_normal_target=False)
    assert normal.target_lap.tolist() == [9]
    assert expanded.target_lap.tolist() == [5, 9]
    assert expanded[LAP_TARGET].iloc[0] == 115.0
    pd.testing.assert_frame_equal(expanded[INPUTS].iloc[:1], windows[INPUTS].iloc[:1])

    prepared.loc[target, "lap_duration"] = float("nan")
    known, _ = make_examples(prepared, race, require_normal_target=False)
    assert known.target_lap.tolist() == [9]


def test_one_bad_lap_removes_four_overlapping_examples(prepared, race):
    prepared.loc[prepared.lap_number.eq(5), "duration_sector_1"] += 0.1
    frame, _ = make_examples(prepared, race)
    coverage = pd.DataFrame([dict(year=2025, session_key=10, circuit="test", examples=len(frame))])
    cleaned = clean_examples(*feature_tables(frame), coverage)
    audit = cleaned.lap_audit
    assert audit.loc[audit.sector_mismatch, "lap_number"].tolist() == [5]
    assert cleaned.lap_time.target_lap.tolist() == [9]
    assert cleaned.sector_times.target_lap.tolist() == [9]
    assert cleaned.window_audit.technical_lap.sum() == cleaned.coverage.removed.sum() == 4


def test_review_only_does_not_remove_laps(prepared, race):
    mask = prepared.lap_number.eq(5)
    prepared.loc[mask, ["lap_duration", "duration_sector_1"]] += 6.0
    frame, _ = make_examples(prepared, race)
    coverage = pd.DataFrame([dict(year=2025, session_key=10, circuit="test", examples=len(frame))])
    cleaned = clean_examples(*feature_tables(frame), coverage)
    audit = cleaned.lap_audit
    assert audit.loc[audit.review_only, "lap_number"].tolist() == [5]
    assert len(cleaned.lap_time) == len(frame)


def messages(start, actions):
    return pd.DataFrame(
        [
            dict(
                date=start + pd.Timedelta(seconds=i),
                message=name,
                flag=None,
                scope="TRACK",
                lap_number=2,
            )
            for i, name in enumerate(actions)
        ]
    )


def test_vsc_to_sc_does_not_add_spurious_restart(prepared):
    start = prepared.date_start.iloc[0]
    control = messages(
        start, ["VSC DEPLOYED", "SAFETY CAR DEPLOYED", "SAFETY CAR DEPLOYED", "SAFETY CAR ENDED"]
    )
    periods, restarts = control_periods(control, prepared)
    assert [mode for _, _, mode in periods] == ["VSC", "SC"]
    assert periods[0][1] == periods[1][0] == control.date.iloc[1]
    assert restarts == [control.date.iloc[-1]]


def test_red_flag_waits_for_actual_start(prepared):
    control = messages(
        prepared.date_start.iloc[0], ["RED FLAG", "SESSION RESUMED", "ROLLING START"]
    )
    periods, restarts = control_periods(control, prepared)
    assert periods == [(control.date.iloc[0], control.date.iloc[-1], "RED")]
    assert restarts == [control.date.iloc[-1]]


def test_vsc_track_clear_does_not_mark_restart(prepared):
    control = messages(prepared.date_start.iloc[0], ["VSC DEPLOYED", "VSC ENDING", "TRACK CLEAR"])
    periods, restarts = control_periods(control, prepared)
    assert periods == [(control.date.iloc[0], control.date.iloc[-1], "VSC")]
    assert restarts == []


def test_safety_car_boundary_precedes_the_next_message(prepared):
    start = prepared.date_start.iloc[0]
    control = messages(start, ["SAFETY CAR DEPLOYED", "SAFETY CAR IN THIS LAP", "RED FLAG"])
    boundary = prepared.loc[prepared.lap_number.eq(3), "date_start"].iloc[0]
    red_flag = boundary + pd.Timedelta(seconds=5)
    control.loc[2, "date"] = red_flag

    periods, restarts = control_periods(control, prepared)
    assert periods == [
        (start, boundary, "SC"),
        (red_flag, prepared.date_end.max(), "RED"),
    ]
    assert restarts == [boundary]
