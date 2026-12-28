"""Разделение по гонкам, преобразование признаков и целевые поправки."""

import numpy as np
import pandas as pd

from .config import KEY, LAP_TARGET, LAPS, SEASONS, SECTOR_TARGETS, SPLITS, TOLERANCE


def split_data(data, calendar):
    """Последние пять гонок 2024 года оставляю для валидации. Тестирую на всём 2025-м."""
    data = data.sort_values(KEY).reset_index(drop=True)
    # гонки для валидации
    val_races = calendar.loc[calendar.year.eq(2024), "session_key"].tail(5).tolist()
    dev = data.loc[data.year.lt(2025)].copy()  # общая обучающая выборка train + validation
    holdout = dev.session_key.isin(val_races)
    # разделение dev на train и validation
    train, val = (
        dev.loc[~holdout].copy(),
        dev.loc[holdout].copy(),
    )
    test = data.loc[data.year.eq(2025)].copy()  # тестовая выборка
    for a, b in [(train, val), (train, test), (val, test)]:
        if not set(a.session_key).isdisjoint(b.session_key):
            raise ValueError("Одна гонка попала в разные выборки")
    if (
        set(val.session_key) != set(val_races)
        or test.session_key.nunique() != 24
        or dev.session_key.nunique() != 46
    ):
        raise ValueError("Изменилось число гонок в выборках")
    if data.duplicated(KEY).any() or set(data.year) != set(SEASONS):
        raise ValueError("Проверьте годы и ключи примеров")
    if not np.allclose(data[SECTOR_TARGETS].sum(axis=1), data[LAP_TARGET], atol=TOLERANCE, rtol=0):
        raise ValueError("Сумма секторов отличается от времени круга")
    split_table = pd.DataFrame(
        [  # таблица со статистикой разделения
            {"split": name, "races": part.session_key.nunique(), "examples": len(part)}
            for name, part in [
                ("train", train),
                ("validation", val),
                ("final_train", dev),
                ("test", test),
            ]
        ]
    )
    return train, val, dev, test, split_table


def history_matrices(frame, mode):  # возвращает 3 отдельных массива с историей кругов
    if mode not in ("direct", "sector"):
        raise ValueError(f"Неизвестный тип модели {mode}")
    columns = [[name] for name in LAPS] if mode == "direct" else SPLITS
    return [frame[cols].to_numpy(dtype=np.float64) for cols in columns]


def numeric_features(frame, mode):  # формирование признаков -> двумерная таблица numpy
    last, previous, oldest = history_matrices(frame, mode)
    return np.column_stack(
        [last, last - previous, previous - oldest, frame["last_lap"], frame["tyre_age_at_finish"]]
    )


# стандартизация признаков(подготовка) z=(x-m)/Q, m - ср. столбца, Q - ст. отклонение
def fit_encoder(frame, mode):
    numbers = numeric_features(frame, mode)
    scale = numbers.std(axis=0)  # стандартное отклонение
    return {
        "center": numbers.mean(axis=0).tolist(),  # среднее значение
        "scale": np.where(scale > 0, scale, 1.0).tolist(),  # чтобы не делить на 0
        "circuits": sorted(int(x) for x in frame.circuit_key.unique()),
        "compounds": sorted(str(x) for x in frame.compound.unique()),
    }


def encode(frame, mode, encoder):  # возвращает готовые стандартизированные признаки
    scaled = (numeric_features(frame, mode) - encoder["center"]) / encoder["scale"]
    # One-hot encoding
    circuits = frame.circuit_key.to_numpy()[:, None] == np.array(encoder["circuits"])
    # One-hot encoding
    compounds = frame.compound.to_numpy()[:, None] == np.array(encoder["compounds"])
    # объединение всех признаков
    x = np.column_stack([scaled, circuits, compounds]).astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError("В признаках есть пропуски или бесконечные значения")
    return x


def targets(frame, mode):  # формирование целевых столбцов
    columns = [LAP_TARGET] if mode == "direct" else SECTOR_TARGETS
    return frame[columns].to_numpy(dtype=np.float64) - history_matrices(frame, mode)[0]
