from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from openf1_pace import experiments
from openf1_pace.cli import parse_args
from openf1_pace.config import KEY, LAPS, SPEED, SPEED_POINTS
from openf1_pace.context import field_pace, race_features, stability_features
from openf1_pace.experiments import compare_baseline, validation_table
from openf1_pace.features import encode, fit_encoder


def test_defaults_do_not_follow_current_directory(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    args = parse_args([])
    assert args.input == root / "data" / "openf1_2023_2025.pkl"
    assert args.output == root / "outputs"
    assert not args.baseline_only


def test_field_pace_excludes_self_stale_and_late_results():
    events = pd.DataFrame(
        {
            "driver_number": [1, 2, 3, 4, 5, 6, 6, 6, 7, 8],
            "finish": [198, 189, 190, 191, 192, 199, 199.5, 205, 20, 196],
            "lap_duration": [1, 90, 91, 92, 93, 94, 5, 7, 10, 20],
            "valid": [True] * 9 + [False],
        }
    )
    pace = field_pace(events, np.array([1]), np.array([200.0]), np.array([90.0]))
    assert pace.loc[0, "count"] == 5
    assert pace.loc[0, "median"] == 92
    assert pace.loc[0, "min_age"] == 1
    few = field_pace(events.iloc[0:5], np.array([1]), np.array([200.0]), np.array([90.0]))
    assert pd.isna(few.loc[0, "median"])


def test_target_time_speed_and_later_laps_are_not_features(laps, windows):
    raw = pd.concat([laps.assign(driver_number=i) for i in range(1, 8)], ignore_index=True)
    for name in SPEED_POINTS:
        raw[name] = raw.lap_number * 10.0
    sample = windows.iloc[:1]
    tables = {"laps": raw, "pit": pd.DataFrame()}
    expected = race_features(sample, tables)
    assert expected["i2_speed"].iloc[0] == 40
    assert expected["i2_speed_change"].iloc[0] == 15
    raw.loc[raw.lap_number.ge(sample.target_lap.iloc[0]), ["lap_duration", *SPEED_POINTS]] = 999.0
    pd.testing.assert_frame_equal(race_features(sample, tables), expected)


def test_imputation_uses_train_medians_and_missing_flags(windows):
    frame = windows.copy()
    frame[SPEED] = 100.0
    enc = fit_encoder(frame, "direct", "speed")
    missing = frame.iloc[:1].copy()
    missing[SPEED] = np.nan
    x = encode(missing, "direct", enc)
    assert np.isfinite(x).all()
    width = len(enc["center"])
    np.testing.assert_array_equal(x[:, width - len(SPEED) : width], 0.0)
    np.testing.assert_array_equal(x[:, width : width + len(SPEED)], 1.0)


def test_stability_is_calculated_within_the_window(windows):
    frame = windows.iloc[:2].copy()
    frame.loc[frame.index[1], LAPS] = [88.0, 90.0, 92.0]
    st = stability_features(frame)
    assert st.mean_abs_change.tolist() == [0, 2]
    assert st.lap_std.iloc[1] == pytest.approx(np.std([88, 90, 92]))
    assert set(st).isdisjoint(KEY)


def test_model_comparison_pairs_the_same_seed():
    scores = pd.DataFrame(
        {
            "mode": "direct",
            "variant": ["base", "base", "peers", "peers"],
            "seed": [1, 2, 2, 1],
            "MAE_s": [0.32, 0.30, 0.29, 0.34],
            "RMSE_s": 0.5,
        }
    )
    paired = compare_baseline(scores)
    np.testing.assert_allclose(paired.gain_ms, [0, 0, 10, -20])
    assert validation_table(scores)["direct"].idxmin() == "base"
    with pytest.raises(ValueError, match="seed"):
        compare_baseline(scores.iloc[1:])


def test_error_threshold_changes_the_metric_and_summary_headers(monkeypatch):
    monkeypatch.setattr(experiments, "STUDY", replace(experiments.STUDY, error_limit_s=0.25))
    metrics = experiments.lap_metrics(pd.Series([90.0, 90.0]), np.array([90.25, 90.4]))
    assert metrics["within_025_pct"] == 50
    assert "within_05_pct" not in metrics

    scores = pd.DataFrame(
        [dict(mode=mode, variant="base", seed=1, **metrics) for mode in ("direct", "sector")]
    )
    paired = compare_baseline(scores)
    summary = experiments.summarize_scores(paired, validation_table(scores))
    assert summary.loc[0, "within_025_pct"] == 50
