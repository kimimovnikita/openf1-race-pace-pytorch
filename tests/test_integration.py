"""Сравнение результатов обучения с таблицами из reports/."""

from pathlib import Path

import pandas as pd
import pytest

from openf1_pace.cleaning import check_pair
from openf1_pace.config import INPUTS, KEY, LAP_TARGET, STUDY
from openf1_pace.evaluation import forecast
from openf1_pace.pipeline import run, run_prediction
from openf1_pace.training import Models

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/openf1_2023_2025.pkl"


@pytest.mark.integration
def test_training_results_and_model_reload(tmp_path):
    predictions, _, _ = run(DATA, tmp_path)
    assert len(predictions) == 18474 and predictions.year.eq(2025).all()
    for name in (
        "split.csv",
        "metrics_2025.csv",
        "sector_metrics_2025.csv",
        "driver_1_mae_2025.csv",
    ):
        saved = pd.read_csv(tmp_path / name)
        expected = pd.read_csv(ROOT / "reports" / name)
        pd.testing.assert_frame_equal(saved, expected, rtol=0, atol=1e-7)
    assert len(list((tmp_path / "figures").glob("*.png"))) == 4
    laps = pd.read_csv(tmp_path / "data/lap_time_clean.csv")
    sectors = pd.read_csv(tmp_path / "data/sector_times_clean.csv")
    data = check_pair(laps, sectors).sort_values(KEY)
    test = data.loc[data.year.eq(2025), INPUTS].head(100)
    replay = forecast(test, Models.load(tmp_path / "models")).reset_index(drop=True)
    expected = predictions[replay.columns].head(100).reset_index(drop=True)
    pd.testing.assert_frame_equal(replay, expected, rtol=0, atol=1e-8)


@pytest.mark.integration
def test_saved_traffic_models_reproduce_both_samples(tmp_path):
    result = run_prediction(DATA, ROOT / "models" / "traffic", tmp_path)
    reports = ROOT / "reports" / "traffic"
    expected = pd.read_csv(reports / "sample_comparison.csv")
    saved = pd.read_csv(tmp_path / "sample_comparison.csv")
    pd.testing.assert_frame_equal(saved, expected, rtol=0, atol=1e-7)

    predictions = result.predictions.loc[result.predictions.filtered]
    scores = pd.read_csv(reports / "test_by_seed.csv").query("variant == 'traffic'")
    for seed in STUDY.seeds:
        error = (predictions[f"sector_traffic_{seed}"] - predictions[LAP_TARGET]).abs()
        expected_mae = scores.loc[scores.seed.eq(seed), "MAE_s"].item()
        assert error.mean() == pytest.approx(expected_mae, abs=1e-7, rel=0)
