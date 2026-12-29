"""Проверка секторных сетей с интервалами на двух выборках тестового сезона."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DATASET, INPUTS, KEY, LAP_TARGET, LAPS, STUDY
from .context import add_features
from .data import RawData, collect_examples
from .model import predict
from .storage import TrafficModels
from .telemetry import RaceTelemetry
from .traffic import add_traffic


@dataclass
class SampleComparison:
    predictions: pd.DataFrame
    metrics: pd.DataFrame


def predict_traffic(frame: pd.DataFrame, models: TrafficModels) -> pd.DataFrame:
    """Для каждого seed получаю время круга как сумму прогнозов трёх секторов."""
    inputs = frame[INPUTS + models.encoder["features"]]
    predictions = frame[KEY].copy()
    predictions["last"] = frame[LAPS[0]]
    for seed, network in models.networks.items():
        sectors = predict(network, inputs, "sector", models.encoder)
        predictions[f"sector_traffic_{seed}"] = sectors.sum(axis=1)
    return predictions


def compare_samples(predictions: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    """Сравниваю среднюю MAE по seed с повтором последнего круга на тех же примерах."""
    model_columns = [name for name in predictions if name.startswith("sector_traffic_")]
    errors = predictions[model_columns].sub(predictions[LAP_TARGET], axis=0).abs()
    last_error = (predictions["last"] - predictions[LAP_TARGET]).abs()
    rows = []
    samples = {"filtered": selected, "history_only": predictions[LAP_TARGET].notna()}
    for name, mask in samples.items():
        mae = errors.loc[mask].mean().mean()
        last_mae = last_error.loc[mask].mean()
        rows.append(
            {
                "sample": name,
                "laps": int(mask.sum()),
                "MAE_s": mae,
                "last_MAE_s": last_mae,
                "gain_vs_last_pct": 100 * (1 - mae / last_mae),
            }
        )
    return pd.DataFrame(rows)


def evaluate_samples(
    raw: RawData,
    calendar: pd.DataFrame,
    telemetry: dict[int, RaceTelemetry],
    test: pd.DataFrame,
    models: TrafficModels,
) -> SampleComparison:
    """В расширенной выборке проверяю только историю и наличие времени для расчёта ошибки."""
    season = calendar.loc[calendar.year.eq(DATASET.test_year)]
    examples, _, _ = collect_examples(raw, season, require_normal_target=False)
    history = examples.sort_values(KEY).reset_index(drop=True)
    inputs = add_traffic(add_features(history, raw), raw, telemetry)
    predictions = predict_traffic(inputs, models)
    predictions[LAP_TARGET] = history[LAP_TARGET]
    predictions["filtered"] = pd.MultiIndex.from_frame(history[KEY]).isin(
        pd.MultiIndex.from_frame(test[KEY])
    )
    selected = predictions.loc[predictions.filtered].reset_index(drop=True)
    pd.testing.assert_frame_equal(selected[KEY], test[KEY].reset_index(drop=True))
    np.testing.assert_allclose(
        selected[LAP_TARGET], test[LAP_TARGET], rtol=0, atol=STUDY.history_tolerance_s
    )
    return SampleComparison(predictions, compare_samples(predictions, predictions.filtered))
