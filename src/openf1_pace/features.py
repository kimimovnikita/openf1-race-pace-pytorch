"""Разделение по гонкам, преобразование признаков и целевые поправки."""

from typing import NamedTuple, TypedDict

import numpy as np
import pandas as pd

from .config import (
    CLEANING,
    DATASET,
    DRS,
    FEATURE_STUDY,
    KEY,
    LAP_TARGET,
    LAPS,
    PEDALS,
    PEERS,
    SEASONS,
    SECTOR_TARGETS,
    SPEED,
    SPLITS,
    Mode,
)


class Splits(NamedTuple):
    train: pd.DataFrame
    val: pd.DataFrame
    dev: pd.DataFrame
    test: pd.DataFrame
    counts: pd.DataFrame


def split_data(data: pd.DataFrame, calendar: pd.DataFrame) -> Splits:
    """Отложенные гонки определяет календарь, даже если в таблице изменён порядок строк."""
    data = data.sort_values(KEY).reset_index(drop=True)
    if "date_start" in calendar:
        calendar = calendar.sort_values("date_start")
    #номера сессий идут не по порядку, поэтому сортирую гонки по дате
    before_test = calendar.loc[calendar.year.lt(DATASET.test_year), "session_key"]
    val_races = before_test.tail(DATASET.validation_races).tolist()
    dev = data.loc[data.year.lt(DATASET.test_year)].copy()
    holdout = dev.session_key.isin(val_races)

    train, val = (
        dev.loc[~holdout].copy(),
        dev.loc[holdout].copy(),
    )
    test = data.loc[data.year.eq(DATASET.test_year)].copy()
    for first, second in [(train, val), (train, test), (val, test)]:
        if not set(first.session_key).isdisjoint(second.session_key):
            raise ValueError("Одна гонка попала в разные выборки")
    if (
        set(val.session_key) != set(val_races)
        or set(test.session_key)
        != set(calendar.loc[calendar.year.eq(DATASET.test_year), "session_key"])
        or set(dev.session_key) != set(before_test)
    ):
        raise ValueError("Изменилось число гонок в выборках")
    if data.duplicated(KEY).any() or set(data.year) != set(SEASONS):
        raise ValueError("Проверьте годы и ключи примеров")
    if not np.allclose(
        data[SECTOR_TARGETS].sum(axis=1), data[LAP_TARGET], atol=CLEANING.sector_tolerance_s, rtol=0
    ):
        raise ValueError("Сумма секторов отличается от времени круга")
    split_table = pd.DataFrame(
        [
            {"split": name, "races": part.session_key.nunique(), "examples": len(part)}
            for name, part in [
                ("train", train),
                ("validation", val),
                ("final_train", dev),
                ("test", test),
            ]
        ]
    )
    return Splits(train, val, dev, test, split_table)


def history_matrices(frame: pd.DataFrame, mode: Mode) -> list[np.ndarray]:
    if mode not in ("direct", "sector"):
        raise ValueError(f"Неизвестный тип модели {mode}")
    columns = [[name] for name in LAPS] if mode == "direct" else SPLITS
    return [frame[cols].to_numpy(dtype=np.float64) for cols in columns]


class Encoder(TypedDict):
    center: list[float]
    scale: list[float]
    medians: list[float]
    circuits: list[int]
    compounds: list[str]
    features: list[str]


def numeric_features(
    frame: pd.DataFrame, mode: Mode, features: list[str] | None = None
) -> np.ndarray:
    last, previous, oldest = history_matrices(frame, mode)
    return np.column_stack(
        [
            last,
            last - previous,
            previous - oldest,
            frame["last_lap"],
            frame["tyre_age_at_finish"],
            frame[features or []].to_numpy(dtype=float),
        ]
    )


def fit_encoder(
    frame: pd.DataFrame, mode: Mode, variant: str = "base", *, features: list[str] | None = None
) -> Encoder:
    """Медианы, масштабы и словари категорий считаются только по обучающим гонкам."""
    features = FEATURE_STUDY.features[variant] if features is None else features
    if set(features).intersection([LAP_TARGET, *SECTOR_TARGETS]):
        raise ValueError("Целевое время попало во входные признаки")
    numbers = numeric_features(frame, mode, features)
    medians = np.nanmedian(numbers, axis=0)
    filled = np.where(np.isnan(numbers), medians, numbers)
    scale = filled.std(axis=0)
    return {
        "center": filled.mean(axis=0).tolist(),
        "scale": np.where(scale > 0, scale, 1.0).tolist(),
        "circuits": sorted(int(x) for x in frame.circuit_key.unique()),
        "compounds": sorted(str(x) for x in frame.compound.unique()),
        "medians": medians.tolist(),
        "features": features,
    }


def encode(frame: pd.DataFrame, mode: Mode, encoder: Encoder) -> np.ndarray:
    features = encoder["features"]
    numbers = numeric_features(frame, mode, features)
    filled = np.where(np.isnan(numbers), encoder["medians"], numbers)
    scaled = (filled - encoder["center"]) / encoder["scale"]
    #по флагу сеть отличит пропуск от реального замера
    missing = [f for f in features if f in SPEED or f in PEERS or f in DRS or f in PEDALS]
    flags = frame[missing].isna().to_numpy()
    circuits = frame.circuit_key.to_numpy()[:, None] == np.array(encoder["circuits"])
    compounds = frame.compound.to_numpy()[:, None] == np.array(encoder["compounds"])
    x = np.column_stack([scaled, flags, circuits, compounds]).astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError("В признаках есть пропуски или бесконечные значения")
    return x


def targets(frame: pd.DataFrame, mode: Mode) -> np.ndarray:
    columns = [LAP_TARGET] if mode == "direct" else SECTOR_TARGETS
    #было 90 с, стало 89,8 с, значит поправка равна -0,2 с
    return frame[columns].to_numpy(dtype=np.float64) - history_matrices(frame, mode)[0]
