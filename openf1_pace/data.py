"""Чтение исходных данных и сбор примеров из четырёх последовательных кругов."""

import hashlib
import io
from pathlib import Path

import pandas as pd

from .config import CONTEXT, KEY, LAP_TARGET, LAPS, SEASONS, SECTOR_TARGETS, SECTORS, SPLITS, TIMES
from .laps import mark_control, prepare_laps

# SHA-256 исходного файла data/openf1_2023_2025.pkl
SOURCE_SHA256 = "274759929599037459a2848b057070f573ac0812e550c0805cc2a25c615fc13d"


def load_bundle(source: Path):
    """Проверка контрольной суммы и загрузка календаря и данных гонок."""
    content = source.read_bytes()
    if hashlib.sha256(content).hexdigest() != SOURCE_SHA256:
        raise ValueError(
            "Файл отличается от исходной выгрузки. Проверьте data/openf1_2023_2025.pkl."
        )
    bundle = pd.read_pickle(io.BytesIO(content))
    raw = bundle["raw"]
    calendar = bundle["races"].copy()

    # начало обработки данных
    calendar = calendar[calendar["year"].isin(SEASONS) & calendar["session_name"].eq("Race")]
    calendar = (
        calendar[~calendar["is_cancelled"].eq(True)]
        .sort_values("date_start")
        .reset_index(drop=True)
    )
    if not calendar.session_key.is_unique or calendar.groupby("year").size().to_dict() != {
        2023: 22,
        2024: 24,
        2025: 24,
    }:
        raise ValueError("В календаре должны быть 70 основных гонок")
    if not set(calendar.session_key).issubset(raw):
        raise ValueError("Есть гонки без исходных данных")
    return raw, calendar


def raw_summary(raw, calendar):
    # собираю сырую сборную солянку с общим обзором данных
    raw_cover = []
    for r in calendar.itertuples(index=False):
        tables = raw[r.session_key]
        for key in ["laps", "pit", "stints", "race_control"]:
            table = tables[key]
            if table.empty:
                if key != "pit":
                    raise ValueError(f"{r.session_key}: пустая таблица {key}")
            else:
                if not table["session_key"].eq(r.session_key).all():
                    raise ValueError(f"{r.session_key}: неверная сессия в {key}")
        laps = tables["laps"]
        raw_cover.append(
            {
                "year": r.year,
                "session_key": r.session_key,
                "circuit": r.circuit_short_name,
                "laps": len(laps),
                "pit": len(tables["pit"]),
                "stints": len(tables["stints"]),
                "messages": len(tables["race_control"]),
                "missing_time": laps.lap_duration.isna().sum(),
                "missing_sector": laps[SECTORS].isna().any(axis=1).sum(),
                "duplicate_keys": laps.duplicated(
                    ["driver_number", "lap_number"], keep=False
                ).sum(),
            }
        )
    return pd.DataFrame(raw_cover)


# добавляет к каждому данные предыдущих кругов и собирает таблицу
def make_examples(data, race):
    data = data.sort_values(["driver_number", "lap_number"]).copy()
    # проверка времени
    times_ok = data[TIMES].gt(0).all(axis=1) & data[TIMES].lt(float("inf")).all(axis=1)
    tyre_ok = (
        data["stint_number"].notna()
        & data["compound"].notna()  # проверка шин
        & ~data["compound"].isin(["UNKNOWN", "TEST_UNKNOWN", ""])
        & data["tyre_age_at_finish"].ge(1)
    )
    data["normal"] = (  # создает столбец normal который помечает круг как годный
        data["lap_number"].gt(1)
        & data["date_start"].notna()
        & data["date_end"].notna()
        & data["is_pit_out_lap"].notna()
        & ~data[["pit_in", "pit_out", "neutralised", "restart"]].any(axis=1)
        & times_ok
        & tyre_ok
    )
    g = data.groupby("driver_number", sort=False)
    # создает rows - приближенный черновик под обучение
    rows = data[["driver_number", "lap_number"]].rename(columns={"lap_number": "target_lap"}).copy()
    rows["year"] = race.year
    rows["session_key"] = race.session_key
    rows["circuit_key"] = race.circuit_key
    rows["last_lap"] = g["lap_number"].shift()
    rows["compound"] = g["compound"].shift()
    rows["tyre_age_at_finish"] = g["tyre_age_at_finish"].shift()
    keep = data["normal"].copy()
    for lag in (1, 2, 3):
        # проверка на нормальность с учетом предыдущих 3 кругов
        keep &= g["normal"].shift(lag).eq(True)
        # проверка что круги подряд
        keep &= g["lap_number"].shift(lag).eq(data["lap_number"] - lag)
        # проверка что 1 и тот же комплект шин, можно и без нее но пусть будет
        keep &= g["stint_number"].shift(lag).eq(data["stint_number"])
        for col in TIMES:
            # времена круга и секторов предыдущих кругов
            rows[f"{col}_prev{lag}"] = g[col].shift(lag)
    for col in TIMES:
        # целевые времена круга и секторов для текущего круга
        rows[f"target_{col}"] = data[col]
    rows = rows.loc[keep].reset_index(drop=True)  # удаление неподходящих кругов
    return rows, data


def collect_examples(raw, calendar):
    """Собираю примеры для всех пилотов. Отдельно оставляю статистику и флаги кругов."""
    all_rows, race_log, lap_flags = [], [], []
    # all_rows - обучающие примеры со всех гонок
    # race_log - статистика обработки каждой гонки
    # lap_flags - инф о пригодности каждого круга
    for race in calendar.itertuples(index=False):
        tables = raw[race.session_key]
        # инфа о кругах, был ли круг заезда/выезда и тп
        joined = prepare_laps(tables["laps"], tables["pit"], tables["stints"])
        # добавляются столбцы neutralised и restart
        marked = mark_control(joined, tables["race_control"])
        # rows - собранные очищенные круги, labelled - просто с доп столбцами
        rows, labelled = make_examples(marked, race)
        all_rows.append(rows)
        flags = labelled[
            [
                "driver_number",
                "lap_number",
                "pit_in",
                "pit_out",
                "neutralised",  # создание отдельной таблицы для анализа разметки кругов
                "restart",
                "normal",
                "stint_number",
                "compound",
            ]
        ].copy()
        flags.insert(0, "session_key", race.session_key)
        flags.insert(0, "year", race.year)
        lap_flags.append(flags)
        race_log.append(
            {
                "year": race.year,
                "session_key": race.session_key,
                "circuit": race.circuit_short_name,
                "status": "ok" if len(rows) else "no_windows",
                "laps": len(labelled),
                "normal_laps": int(labelled.normal.sum()),
                "examples": len(rows),
            }
        )
    examples = pd.concat(all_rows, ignore_index=True)
    coverage = pd.DataFrame(race_log)
    if examples.duplicated(KEY).any() or len(examples) != coverage["examples"].sum():
        raise ValueError("Нарушена уникальность или количество обучающих примеров")
    return examples, coverage, pd.concat(lap_flags, ignore_index=True)


def feature_tables(examples):
    """Два набора признаков для одних и тех же целевых кругов."""
    laps = examples[KEY + CONTEXT + LAPS + [LAP_TARGET]].copy()
    sectors = examples[KEY + CONTEXT + sum(SPLITS, []) + SECTOR_TARGETS].copy()
    return laps, sectors
