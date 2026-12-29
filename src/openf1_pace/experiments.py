"""Сравнение прогнозов на одинаковых гонках и seed."""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import FEATURE_STUDY, KEY, LAP_TARGET, STUDY, TRAINING, Experiment
from .evaluation import measures
from .features import Splits
from .model import predict
from .storage import TrafficModels
from .training import best_epoch, configure_torch, fit_network

logger = logging.getLogger(__name__)


def lap_metrics(truth: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    scores = measures(truth, predicted)
    within = (truth - predicted).abs().le(STUDY.error_limit_s)
    return {
        "MAE_s": scores["MAE_s"],
        "RMSE_s": scores["RMSE_s"],
        STUDY.within_pct_column: 100 * within.mean(),
    }


def validate_variants(
    train: pd.DataFrame, val: pd.DataFrame, experiment: Experiment = FEATURE_STUDY
) -> pd.DataFrame:
    """Число эпох подбирается для каждой комбинации сети, группы признаков и seed."""
    configure_torch()
    rows = []
    for mode in experiment.modes:
        for variant, features in experiment.features.items():
            for seed in STUDY.seeds:
                net, enc, curve = fit_network(
                    train, mode, TRAINING.max_epochs, val, seed=seed, features=features
                )
                prediction = predict(net, val, mode, enc).sum(axis=1)
                rows.append(
                    dict(
                        mode=mode,
                        variant=variant,
                        seed=seed,
                        epochs=best_epoch(curve),
                        **lap_metrics(val[LAP_TARGET], prediction),
                    )
                )
            logger.debug("Валидация %s %s", mode, variant)
    return pd.DataFrame(rows)


def validation_table(
    validation: pd.DataFrame, experiment: Experiment = FEATURE_STUDY
) -> pd.DataFrame:
    table = validation.pivot_table(index="variant", columns="mode", values="MAE_s", aggfunc="mean")
    return table.reindex(index=list(experiment.features), columns=list(experiment.modes))


def compare_baseline(scores: pd.DataFrame) -> pd.DataFrame:
    """Положительная разница означает, что MAE нового варианта меньше исходной."""
    #сравниваю с базой на том же seed, чтобы учесть разброс между запусками
    keys = ["mode", "seed"]
    base = scores.loc[scores["variant"].eq("base"), [*keys, "MAE_s", "RMSE_s"]]
    result = scores.merge(base, on=keys, how="left", suffixes=("", "_base"), validate="many_to_one")
    if result["MAE_s_base"].isna().any():
        raise ValueError("Нет исходной сети с тем же seed")
    result["gain_ms"] = 1000 * (result["MAE_s_base"] - result["MAE_s"])
    result["gain_RMSE_ms"] = 1000 * (result["RMSE_s_base"] - result["RMSE_s"])
    return result


def evaluate_variants(
    dev: pd.DataFrame,
    test: pd.DataFrame,
    validation: pd.DataFrame,
    experiment: Experiment = FEATURE_STUDY,
) -> tuple[pd.DataFrame, pd.DataFrame, TrafficModels | None]:
    """Повторное обучение на всех гонках до тестового сезона с фиксированным числом эпох."""
    rows, columns = [], {}
    traffic_models = None
    for (mode, variant), runs in validation.groupby(["mode", "variant"], sort=False):
        for run in runs.itertuples(index=False):
            net, enc, _ = fit_network(
                dev, mode, run.epochs, seed=run.seed, features=experiment.features[variant]
            )
            if mode == "sector" and variant == "traffic":
                #все сети обучаются на одной выборке, поэтому для них достаточно одного encoder
                if traffic_models is None:
                    traffic_models = TrafficModels(networks={}, encoder=enc)
                if traffic_models.encoder != enc:
                    raise ValueError("Разные параметры подготовки признаков для разных seed")
                traffic_models.networks[run.seed] = net
            prediction = predict(net, test, mode, enc).sum(axis=1)
            rows.append(
                dict(
                    mode=mode,
                    variant=variant,
                    seed=run.seed,
                    epochs=run.epochs,
                    **lap_metrics(test[LAP_TARGET], prediction),
                )
            )
            columns[f"{mode}_{variant}_{run.seed}"] = prediction
        logger.debug("Тест %s %s", mode, variant)
    predictions = test[KEY + [LAP_TARGET, "lap_std"]].join(pd.DataFrame(columns, index=test.index))
    expected = len(experiment.modes) * len(experiment.features) * len(STUDY.seeds)
    if predictions.isna().any().any() or len(columns) != expected:
        raise ValueError("Неполный набор прогнозов")
    return compare_baseline(pd.DataFrame(rows)), predictions, traffic_models


def summarize_scores(scores: pd.DataFrame, val_mae: pd.DataFrame) -> pd.DataFrame:
    selected = val_mae.idxmin().to_dict()
    summary = (
        scores.groupby(["mode", "variant"], sort=False)
        .agg(
            MAE_s=("MAE_s", "mean"),
            RMSE_s=("RMSE_s", "mean"),
            **{STUDY.within_pct_column: (STUDY.within_pct_column, "mean")},
            std_MAE_s=("MAE_s", "std"),
            gain_ms=("gain_ms", "mean"),
            gain_RMSE_ms=("gain_RMSE_ms", "mean"),
            wins=("gain_ms", lambda s: int((s > 0).sum())),
        )
        .reset_index()
    )
    summary["selected_val"] = summary["mode"].map(selected).eq(summary["variant"])
    summary["validation_MAE_s"] = [
        val_mae.at[v, m] for m, v in zip(summary["mode"], summary["variant"])
    ]
    return summary


@dataclass
class Study:
    validation: pd.DataFrame
    scores: pd.DataFrame
    predictions: pd.DataFrame
    summary: pd.DataFrame
    traffic_models: TrafficModels | None = None


def run_study(parts: Splits, experiment: Experiment = FEATURE_STUDY) -> Study:
    validation = validate_variants(parts.train, parts.val, experiment)
    val_mae = validation_table(validation, experiment)
    scores, predictions, traffic_models = evaluate_variants(
        parts.dev, parts.test, validation, experiment
    )
    return Study(
        validation=validation,
        scores=scores,
        predictions=predictions,
        summary=summarize_scores(scores, val_mae),
        traffic_models=traffic_models,
    )
