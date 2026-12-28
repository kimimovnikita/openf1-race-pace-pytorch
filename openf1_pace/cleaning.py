"""Проверка кругов и исключение всех окон, в которые попал плохой круг."""

import numpy as np
import pandas as pd

from .config import CONTEXT, DRIVER, KEY, LAP, SEASONS, SECTORS, TIMES, TOLERANCE


# сравнивает 2 таблицы, чтобы убедиться что модели будут обучаться на одном наборе данных
def check_pair(left, right):
    if left[KEY].isna().any().any() or right[KEY].isna().any().any():
        raise ValueError("Missing example key in input tables")
    # последний параметр добавляет к таблице по секторам в каждому столбцу _sector
    paired = left.merge(
        right, on=KEY, how="outer", indicator=True, validate="one_to_one", suffixes=("", "_sector")
    )
    # проверка присутствует ли каждая строка в обеих таблицах
    if not paired["_merge"].eq("both").all():
        raise ValueError("Example keys differ between input tables")
    # приводит строки в порядок из изначальной таблицы
    paired = paired.set_index(KEY).reindex(pd.MultiIndex.from_frame(left[KEY])).reset_index()
    # проверка что значения двух соответствующих столбцов в обеих таблицах совпадают
    for col in CONTEXT:
        a, b = paired[col], paired[col + "_sector"]
        if not (a.eq(b) | (a.isna() & b.isna())).fillna(False).all():
            raise ValueError(f"Inconsistent context between input files: {col}")
    # возвращаем объединенную таблицу с признаками и целевыми значениями обеих моделей
    return paired.drop(columns=["_merge"] + [c + "_sector" for c in CONTEXT])


def audit_laps(windows):
    """Восстанавливаю круги из окон, сверяю копии, сумму секторов и данные шин."""
    parts = []
    for lag in range(4):
        block = windows[KEY + ["compound", "tyre_age_at_finish", "circuit_key"]].copy()
        block["lap_number"] = block["target_lap"] - lag
        block["tyre_age"] = block["tyre_age_at_finish"] + 1 - lag
        for name in TIMES:  # восстановление времен секторов и круга
            field = f"target_{name}" if lag == 0 else f"{name}_prev{lag}"
            block[name] = pd.to_numeric(windows[field], errors="coerce")
        parts.append(block[LAP + ["circuit_key", "compound", "tyre_age", *TIMES]])
    # объединение всех восстановленных кругов
    appearances = pd.concat(parts, ignore_index=True)
    values = ["circuit_key", "compound", "tyre_age", *TIMES]
    copies = appearances.drop_duplicates(LAP + values).copy()  # удаление всех копий
    conflicts = copies.duplicated(LAP, keep=False)
    copies["conflict"] = conflicts  # помечаем круги у которых расходится время
    # сводная таблица нормальных кругов
    laps_audit = copies.drop_duplicates(LAP).copy().sort_values(LAP).reset_index(drop=True)
    # расчет суммы секторов
    laps_audit["sector_sum"] = laps_audit[SECTORS].sum(axis=1, min_count=3)
    # разница между суммой секторов и общим временем
    laps_audit["sector_diff"] = (laps_audit["sector_sum"] - laps_audit["lap_duration"]).abs()
    laps_audit["invalid_timing"] = ~np.isfinite(laps_audit[TIMES]).all(axis=1) | laps_audit[
        TIMES
    ].le(0).any(axis=1)
    # запас из-за особенностей питона
    laps_audit["sector_mismatch"] = laps_audit["sector_diff"].gt(TOLERANCE + 1e-9)
    # проверка всего связанного с шинами и трассой на корректность
    laps_audit["invalid_context"] = (
        laps_audit[["circuit_key", "compound", "tyre_age"]].isna().any(axis=1)
        | laps_audit["compound"].isin(["", "UNKNOWN", "TEST_UNKNOWN"])
        | ~np.isfinite(laps_audit["tyre_age"])
        | laps_audit["tyre_age"].lt(1)
    )
    technical = ["conflict", "invalid_timing", "sector_mismatch", "invalid_context"]
    # помечает круг как проблемный
    laps_audit["technical_issue"] = laps_audit[technical].any(axis=1)
    return laps_audit, technical


def check_pace(laps_audit, technical, coverage):
    """Отмечаю задержки. Круги с флагом review_only остаются в выборке."""
    # замена некорректного времени пропуском
    clean_time = laps_audit["lap_duration"].mask(laps_audit["technical_issue"])
    drivers = laps_audit.groupby(DRIVER, sort=False)
    history = {}
    for lag in (1, 2, 3):
        # проверка идут ли круги последовательно
        adjacent = drivers["lap_number"].shift(lag).eq(laps_audit["lap_number"] - lag)
        # проверка одного состава и последовательного возраста шин
        same_tyre = drivers["compound"].shift(lag).eq(laps_audit["compound"]) & drivers[
            "tyre_age"
        ].shift(lag).eq(laps_audit["tyre_age"] - lag)
        # получаем время предыдущего круга
        previous = clean_time.groupby([laps_audit[k] for k in DRIVER]).shift(lag)
        # сохраняем время только при соблюдении условий
        history[lag] = previous.where(adjacent & same_tyre)
    history = pd.DataFrame(history)
    laps_audit["own_median"] = history.median(axis=1, skipna=False)  # медиана своего времени
    laps_audit["own_delta"] = clean_time - laps_audit["own_median"]

    dry = ["SOFT", "MEDIUM", "HARD"]
    # объединяем все сухие составы одним значением
    tyre_group = laps_audit["compound"].replace(dict.fromkeys(dry, "DRY"))
    groups = ["year", "session_key", "lap_number", "tyre_group"]
    peers = laps_audit.loc[clean_time.notna(), LAP + ["lap_duration"]].copy()
    peers["tyre_group"] = tyre_group.loc[peers.index]
    # сравнение времени пилота с временем соперников
    # self_merge
    comparisons = peers.merge(
        peers[groups + ["driver_number", "lap_duration"]], on=groups, suffixes=("", "_other")
    )
    comparisons = comparisons[comparisons["driver_number"].ne(comparisons["driver_number_other"])]
    peer_stats = comparisons.groupby(LAP)["lap_duration_other"].agg(
        peer_count="size", peer_median="median"
    )
    laps_audit = laps_audit.join(peer_stats, on=LAP)
    laps_audit["peer_count"] = laps_audit["peer_count"].fillna(0).astype(int)
    laps_audit["peer_delta"] = laps_audit["lap_duration"] - laps_audit["peer_median"]
    reference = laps_audit[["own_median", "peer_median"]].max(axis=1, skipna=False)
    can_compare = ~laps_audit["technical_issue"] & laps_audit["peer_count"].ge(5)
    laps_audit["excess_s"] = (laps_audit["lap_duration"] - reference).where(can_compare)
    laps_audit["excess_frac"] = laps_audit["excess_s"] / reference
    laps_audit["exceptional_delay"] = laps_audit["excess_s"].ge(15) & laps_audit["excess_frac"].ge(
        0.20
    )
    # круг нормальный по первоначальной проверке, но отклонение в 5|10 секунд
    laps_audit["review_only"] = (
        ~laps_audit["technical_issue"]
        & ~laps_audit["exceptional_delay"]
        & (laps_audit["own_delta"].abs().ge(5) | laps_audit["peer_delta"].abs().ge(10))
    )
    laps_audit["reason"] = ""
    for flag in technical + ["exceptional_delay"]:
        mask = laps_audit[flag]
        laps_audit.loc[mask, "reason"] += flag + "|"
    laps_audit["reason"] = laps_audit["reason"].str.rstrip("|")
    # проверяем что причина исключения не пустая
    laps_audit["excluded"] = laps_audit["reason"].ne("")
    # добавляем информацию по трассе
    laps_audit = laps_audit.merge(
        coverage[["year", "session_key", "circuit"]],
        on=["year", "session_key"],
        how="left",
        validate="many_to_one",
    )
    return laps_audit


def audit_windows(windows, laps_audit):
    """Если круг исключён, убираю его из целей и из истории трёх следующих примеров."""
    window_audit = windows[KEY].copy()
    bad_layout = (
        windows["target_lap"].ne(windows["last_lap"] + 1)  # проверяем правильность формирования
        | ~windows["year"].isin(SEASONS)
        | windows["target_lap"].lt(5)
    )
    window_audit["bad_layout"] = bad_layout  # просто повторная проверка на всякий случай
    window_audit["technical_lap"] = False
    window_audit["atypical_lap"] = False
    # причины исключения
    window_audit["details"] = np.where(bad_layout, "invalid_window|", "")
    lap_map = laps_audit.set_index(LAP)  # составной индекс
    for lag in (0, 1, 2, 3):
        role = "target" if lag == 0 else f"prev{lag}"
        # формирование идентификаторов кругов для текущей позиции
        keys = windows[DRIVER].assign(lap_number=windows["target_lap"] - lag)
        # преобразование таблицы с идентификаторами в составной индекс
        mapped = lap_map.reindex(pd.MultiIndex.from_frame(keys))
        if mapped["excluded"].isna().any():  # проверка наличия каждого круга
            raise ValueError("Missing lap in audit")
        problem = mapped["excluded"].to_numpy(dtype=bool)
        # наличие технической ошибки хотя бы в 1 из 4 кругов
        window_audit["technical_lap"] |= mapped["technical_issue"].to_numpy(dtype=bool)
        # наличие хотя бы 1 аномально медленного круга
        window_audit["atypical_lap"] |= mapped["exceptional_delay"].to_numpy(dtype=bool)
        window_audit.loc[problem, "details"] += (  # получаем подробную причину исключения
            role
            + " lap "
            + keys.loc[problem, "lap_number"].astype(str)
            + " "
            + mapped.loc[problem, "reason"].to_numpy()
            + "|"
        )
    window_audit["details"] = window_audit["details"].str.rstrip("|")
    # финальное решение
    window_audit["decision"] = np.select(
        [window_audit["bad_layout"], window_audit["technical_lap"], window_audit["atypical_lap"]],
        ["invalid_window", "inconsistent_lap", "exceptional_delay"],
        default="keep",
    )
    return window_audit


def clean_examples(lap_time, sector_times, coverage):
    windows = check_pair(lap_time, sector_times)
    laps_audit, technical = audit_laps(windows)
    laps_audit = check_pace(laps_audit, technical, coverage)
    window_audit = audit_windows(windows, laps_audit)
    # ключи для пригодных обучающих примеров
    keep_keys = window_audit.loc[window_audit["decision"].eq("keep"), KEY]
    # таблица идентификаторов сопоставляется с таблицей примеров
    lap_clean = keep_keys.merge(lap_time, on=KEY, validate="one_to_one")[lap_time.columns]
    # то  же самое по секторам
    sector_clean = keep_keys.merge(sector_times, on=KEY, validate="one_to_one")[
        sector_times.columns
    ]
    if not lap_clean[KEY].equals(sector_clean[KEY]) or len(lap_clean) != len(keep_keys):
        raise ValueError("Ключи примеров после очистки не совпадают")
    if lap_clean.isna().any().any() or sector_clean.isna().any().any():
        raise ValueError("После очистки остались пропуски")
    per_race = (
        window_audit.assign(kept=window_audit["decision"].eq("keep"))
        .groupby(["year", "session_key"], as_index=False)
        .agg(kept=("kept", "sum"))
    )
    audit_coverage = coverage.merge(
        per_race, on=["year", "session_key"], how="left", validate="one_to_one"
    )
    audit_coverage["kept"] = audit_coverage["kept"].fillna(0).astype(int)
    audit_coverage["removed"] = audit_coverage["examples"] - audit_coverage["kept"]
    return lap_clean, sector_clean, laps_audit, window_audit, audit_coverage
