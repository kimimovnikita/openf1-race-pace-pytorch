import numpy as np
import pandas as pd
import pytest

from openf1_pace.config import INPUTS, KEY, LAP_TARGET, SECTOR_TARGETS, TRAFFIC_STUDY
from openf1_pace.evaluation import driver_periods, forecast, measures
from openf1_pace.features import encode, fit_encoder, numeric_features, split_data, targets
from openf1_pace.inference import compare_samples, predict_traffic
from openf1_pace.storage import TrafficModels
from openf1_pace.training import Models, fit_network


def test_only_history_is_used_for_input(windows):
    assert set(INPUTS).isdisjoint(KEY + [LAP_TARGET] + SECTOR_TARGETS)
    windows["lap_duration_prev1"] = 89.0
    windows["lap_duration_prev2"] = 91.0
    np.testing.assert_allclose(numeric_features(windows, "direct")[0, :3], [89.0, -2.0, 1.0])
    np.testing.assert_allclose(targets(windows, "direct"), 1.0)
    np.testing.assert_allclose(targets(windows, "sector"), 0.0)
    enc = fit_encoder(windows, "direct")
    unseen = windows.assign(compound="WET", circuit_key=1000)
    x = encode(unseen, "direct", enc)
    assert np.isfinite(x).all()
    np.testing.assert_array_equal(x[:, -2:], 0.0)


def test_model_round_trip(windows, tmp_path):
    nets, encoders = {}, {}
    for mode in ("direct", "sector"):
        net, enc, _ = fit_network(windows, mode, epochs=1)
        nets[mode], encoders[mode] = net, enc
    width = encode(windows, "direct", encoders["direct"]).shape[1]
    models = Models(nets, encoders, np.zeros(width + 1))
    models.save(tmp_path)
    before = forecast(windows[INPUTS], models)
    after = forecast(windows[INPUTS], Models.load(tmp_path))
    pd.testing.assert_frame_equal(before, after)
    np.testing.assert_allclose(after.sector, after[["pred_S1", "pred_S2", "pred_S3"]].sum(axis=1))


def test_traffic_models_round_trip(windows, tmp_path):
    features = TRAFFIC_STUDY.features["traffic"]
    windows[features] = 0.0
    windows["front_gap"] = [1.0, 0.5, 2.0, np.nan, 3.2]
    networks = {}
    for seed in (7, 19):
        net, encoder, _ = fit_network(windows, "sector", epochs=1, seed=seed, features=features)
        networks[seed] = net
    models = TrafficModels(networks, encoder)
    models.save(tmp_path)
    restored = TrafficModels.load(tmp_path)
    assert restored.encoder == encoder
    inputs = windows[KEY + INPUTS + features]
    pd.testing.assert_frame_equal(predict_traffic(inputs, models), predict_traffic(inputs, restored))


def test_sample_comparison_averages_errors_not_predictions():
    predictions = pd.DataFrame(
        {
            LAP_TARGET: [90.0, 100.0],
            "last": [92.0, 106.0],
            "sector_traffic_7": [89.0, 96.0],
            "sector_traffic_19": [91.0, 104.0],
        }
    )
    report = compare_samples(predictions, pd.Series([True, False])).set_index("sample")
    assert report.loc["filtered", "MAE_s"] == 1
    assert report.loc["history_only", "MAE_s"] == 2.5
    assert report.loc["history_only", "gain_vs_last_pct"] == 37.5


def test_metrics_in_seconds():
    values = measures([90, 93], [91, 90])
    assert values["MAE_s"] == 2
    assert values["RMSE_s"] == pytest.approx(np.sqrt(5))
    with pytest.raises(ValueError):
        measures([1, 2], [1])


def test_split_uses_calendar_order(windows):
    sample = pd.concat([windows.iloc[[0]]] * 70, ignore_index=True)
    sample["year"] = [2023] * 22 + [2024] * 24 + [2025] * 24
    sample["session_key"] = list(reversed(range(70)))
    calendar = sample[["year", "session_key"]].copy()
    train, val, dev, test, _ = split_data(sample, calendar)
    assert set(val.session_key) == set(calendar[calendar.year.eq(2024)].tail(5).session_key)
    assert set(train.session_key).isdisjoint(val.session_key)
    assert len(dev) == 46 and len(test) == 24
    assert set(dev.session_key).isdisjoint(test.session_key)


def test_missing_races_do_not_shift_periods_and_laps_are_weighted_equally():
    calendar = pd.DataFrame({"year": 2025, "session_key": range(1, 25), "date_start": range(1, 25)})
    results = pd.DataFrame(
        {
            "driver_number": [1, 1, 1, 1, 1, 4],
            "session_key": [8, 9, 9, 16, 17, 17],
            "target_lap": [5, 5, 6, 5, 5, 5],
            "last": 90.0,
            LAP_TARGET: [91.0, 91.0, 91.0, 94.0, 90.0, 200.0],
            "abs_error_sector": 0.1,
            "abs_error_direct": 0.2,
        }
    )
    stats = driver_periods(results, calendar.sample(frac=1, random_state=5))
    assert stats.laps.tolist() == [1, 3, 1]
    assert stats.races.tolist() == [1, 2, 1]
    assert stats["last"].tolist() == [1.0, 2.0, 0.0]
