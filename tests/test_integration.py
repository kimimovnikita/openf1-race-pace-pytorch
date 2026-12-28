"""Сравнение результатов обучения с таблицами из reports/."""

from pathlib import Path

import pandas as pd
import pytest

from openf1_pace.cleaning import check_pair
from openf1_pace.config import INPUTS, KEY
from openf1_pace.evaluation import forecast
from openf1_pace.pipeline import run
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
