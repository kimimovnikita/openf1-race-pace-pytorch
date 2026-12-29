"""Проверка кругов и исключение всех окон, в которые попал плохой круг."""

from typing import NamedTuple

import numpy as np
import pandas as pd

from .config import (
    CLEANING,
    CONTEXT,
    DRIVER,
    KEY,
    LAGS,
    LAP,
    SEASONS,
    SECTORS,
    TIMES,
    CleaningConfig,
)


def check_pair(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    """Проверяет совпадение ключей и контекста у обеих моделей."""
    if left[KEY].isna().any().any() or right[KEY].isna().any().any():
        raise ValueError("В исходных таблицах есть пропуски в ключах примеров")

    paired = left.merge(
        right, on=KEY, how="outer", indicator=True, validate="one_to_one", suffixes=("", "_sector")
    )

    if not paired["_merge"].eq("both").all():
        raise ValueError("Ключи примеров в исходных таблицах отличаются")

    paired = paired.set_index(KEY).reindex(pd.MultiIndex.from_frame(left[KEY])).reset_index()

    for col in CONTEXT:
        a, b = paired[col], paired[col + "_sector"]
        if not (a.eq(b) | (a.isna() & b.isna())).fillna(False).all():
            raise ValueError(f"Значения столбца {col} в двух таблицах отличаются")

    return paired.drop(columns=["_merge"] + [c + "_sector" for c in CONTEXT])


def audit_laps(
    windows: pd.DataFrame, config: CleaningConfig = CLEANING
) -> tuple[pd.DataFrame, list[str]]:
    """Восстанавливаю круги из окон, сверяю копии, сумму секторов и данные шин."""
    parts = []
    for lag in (0, *LAGS):
        block = windows[KEY + ["compound", "tyre_age_at_finish", "circuit_key"]].copy()
        block["lap_number"] = block["target_lap"] - lag
        #для цели прибавляю 1 круг к возрасту шин на prev1, для prev2 вычитаю 1
        block["tyre_age"] = block["tyre_age_at_finish"] + 1 - lag
        for name in TIMES:
            field = f"target_{name}" if lag == 0 else f"{name}_prev{lag}"
            block[name] = pd.to_numeric(windows[field], errors="coerce")
        parts.append(block[LAP + ["circuit_key", "compound", "tyre_age", *TIMES]])

    appearances = pd.concat(parts, ignore_index=True)
    values = ["circuit_key", "compound", "tyre_age", *TIMES]
    copies = appearances.drop_duplicates(LAP + values).copy()
    conflicts = copies.duplicated(LAP, keep=False)
    copies["conflict"] = conflicts

    laps_audit = copies.drop_duplicates(LAP).copy().sort_values(LAP).reset_index(drop=True)

    laps_audit["sector_sum"] = laps_audit[SECTORS].sum(axis=1, min_count=len(SECTORS))

    laps_audit["sector_diff"] = (laps_audit["sector_sum"] - laps_audit["lap_duration"]).abs()
    laps_audit["invalid_timing"] = ~np.isfinite(laps_audit[TIMES]).all(axis=1) | laps_audit[
        TIMES
    ].le(0).any(axis=1)

    laps_audit["sector_mismatch"] = laps_audit["sector_diff"].gt(
        config.sector_tolerance_s + config.rounding_margin_s
    )

    laps_audit["invalid_context"] = (
        laps_audit[["circuit_key", "compound", "tyre_age"]].isna().any(axis=1)
        | laps_audit["compound"].isin(["", "UNKNOWN", "TEST_UNKNOWN"])
        | ~np.isfinite(laps_audit["tyre_age"])
        | laps_audit["tyre_age"].lt(1)
    )
    technical = ["conflict", "invalid_timing", "sector_mismatch", "invalid_context"]

    laps_audit["technical_issue"] = laps_audit[technical].any(axis=1)
    return laps_audit, technical


def driver_median(laps: pd.DataFrame, valid_time: pd.Series) -> pd.Series:
    """Три соседних круга должны быть на одном комплекте шин."""
    drivers = laps.groupby(DRIVER, sort=False)
    times = valid_time.groupby([laps[key] for key in DRIVER])
    history = {}
    for lag in LAGS:
        adjacent = drivers["lap_number"].shift(lag).eq(laps["lap_number"] - lag)
        same_tyre = drivers["compound"].shift(lag).eq(laps["compound"]) & drivers["tyre_age"].shift(
            lag
        ).eq(laps["tyre_age"] - lag)
        history[lag] = times.shift(lag).where(adjacent & same_tyre)
    return pd.DataFrame(history).median(axis=1, skipna=False)


def audit_peers(laps: pd.DataFrame) -> pd.DataFrame:
    """Ориентир только для проверки аномалий. Пилоты могли финишировать позже."""
    peers = laps.loc[~laps["technical_issue"], LAP + ["lap_duration", "compound"]].copy()
    #сухие составы объединяю, дождевые оставляю отдельно
    peers["tyre_group"] = peers["compound"].replace(
        dict.fromkeys(["SOFT", "MEDIUM", "HARD"], "DRY")
    )
    groups = ["year", "session_key", "lap_number", "tyre_group"]
    pairs = peers.merge(
        peers[groups + ["driver_number", "lap_duration"]], on=groups, suffixes=("", "_other")
    )
    rivals = pairs[pairs["driver_number"].ne(pairs["driver_number_other"])]
    return rivals.groupby(LAP)["lap_duration_other"].agg(peer_count="size", peer_median="median")


def flag_delays(laps: pd.DataFrame, config: CleaningConfig) -> pd.DataFrame:
    result = laps.copy()
    #сравниваю с большей из двух медиан, чтобы круг был медленнее обеих
    reference = result[["own_median", "peer_median"]].max(axis=1, skipna=False)
    valid = ~result["technical_issue"] & result["peer_count"].ge(config.min_peers)
    result["excess_s"] = (result["lap_duration"] - reference).where(valid)
    result["excess_frac"] = result["excess_s"] / reference
    result["exceptional_delay"] = result["excess_s"].ge(config.delay_s) & result["excess_frac"].ge(
        config.delay_fraction
    )
    result["review_only"] = (
        ~result["technical_issue"]
        & ~result["exceptional_delay"]
        & (
            result["own_delta"].abs().ge(config.review_driver_s)
            | result["peer_delta"].abs().ge(config.review_peers_s)
        )
    )
    return result


def exclusion_reasons(laps: pd.DataFrame, flags: list[str]) -> pd.Series:
    reasons = pd.Series("", index=laps.index, dtype="object")
    for flag in flags:
        reasons.loc[laps[flag]] += flag + "|"
    return reasons.str.rstrip("|")


def check_pace(
    laps: pd.DataFrame,
    technical: list[str],
    coverage: pd.DataFrame,
    config: CleaningConfig = CLEANING,
) -> pd.DataFrame:
    """Флаг review_only сохраняет круг в выборке."""
    valid_time = laps["lap_duration"].mask(laps["technical_issue"])
    result = laps.join(audit_peers(laps), on=LAP)
    result["peer_count"] = result["peer_count"].fillna(0).astype(int)
    result["own_median"] = driver_median(laps, valid_time)
    result["own_delta"] = valid_time - result["own_median"]
    result["peer_delta"] = valid_time - result["peer_median"]
    result = flag_delays(result, config)
    result["reason"] = exclusion_reasons(result, [*technical, "exceptional_delay"])
    result["excluded"] = result["reason"].ne("")
    return result.merge(
        coverage[["year", "session_key", "circuit"]],
        on=["year", "session_key"],
        how="left",
        validate="many_to_one",
    )


def audit_windows(windows: pd.DataFrame, laps_audit: pd.DataFrame) -> pd.DataFrame:
    """Если круг исключён, убираю его из целей и из истории трёх следующих примеров."""
    window_audit = windows[KEY].copy()
    bad_layout = (
        windows["target_lap"].ne(windows["last_lap"] + 1)
        | ~windows["year"].isin(SEASONS)
        | windows["target_lap"].lt(2 + len(LAGS))
    )
    window_audit["bad_layout"] = bad_layout
    window_audit["technical_lap"] = False
    window_audit["atypical_lap"] = False

    window_audit["details"] = np.where(bad_layout, "invalid_window|", "")
    lap_map = laps_audit.set_index(LAP)
    #один круг может попасть в 4 примера, поэтому проверяю все 4 позиции
    for lag in (0, *LAGS):
        role = "target" if lag == 0 else f"prev{lag}"

        keys = windows[DRIVER].assign(lap_number=windows["target_lap"] - lag)
        mapped = lap_map.reindex(pd.MultiIndex.from_frame(keys))
        if mapped["excluded"].isna().any():
            raise ValueError("Круг отсутствует в таблице проверки")
        problem = mapped["excluded"].to_numpy(dtype=bool)
        window_audit["technical_lap"] |= mapped["technical_issue"].to_numpy(dtype=bool)
        window_audit["atypical_lap"] |= mapped["exceptional_delay"].to_numpy(dtype=bool)
        window_audit.loc[problem, "details"] += (
            role
            + " lap "
            + keys.loc[problem, "lap_number"].astype(str)
            + " "
            + mapped.loc[problem, "reason"].to_numpy()
            + "|"
        )
    window_audit["details"] = window_audit["details"].str.rstrip("|")

    window_audit["decision"] = np.select(
        [window_audit["bad_layout"], window_audit["technical_lap"], window_audit["atypical_lap"]],
        ["invalid_window", "inconsistent_lap", "exceptional_delay"],
        default="keep",
    )
    return window_audit


class CleanedExamples(NamedTuple):
    lap_time: pd.DataFrame
    sector_times: pd.DataFrame
    lap_audit: pd.DataFrame
    window_audit: pd.DataFrame
    coverage: pd.DataFrame


def clean_examples(
    lap_time: pd.DataFrame, sector_times: pd.DataFrame, coverage: pd.DataFrame
) -> CleanedExamples:
    windows = check_pair(lap_time, sector_times)
    laps_audit, technical = audit_laps(windows)
    laps_audit = check_pace(laps_audit, technical, coverage)
    window_audit = audit_windows(windows, laps_audit)

    keep_keys = window_audit.loc[window_audit["decision"].eq("keep"), KEY]
    lap_clean = keep_keys.merge(lap_time, on=KEY, validate="one_to_one")[lap_time.columns]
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
    return CleanedExamples(
        lap_time=lap_clean,
        sector_times=sector_clean,
        lap_audit=laps_audit,
        window_audit=window_audit,
        coverage=audit_coverage,
    )
