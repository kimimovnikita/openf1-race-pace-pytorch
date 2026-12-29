"""Настройки исходных данных, отбора кругов и экспериментов."""

from dataclasses import dataclass
from decimal import Decimal
from typing import Literal


@dataclass(frozen=True)
class DatasetConfig:
    filename: str = "openf1_2023_2025.pkl"
    sha256: str = "274759929599037459a2848b057070f573ac0812e550c0805cc2a25c615fc13d"
    race_counts: tuple[tuple[int, int], ...] = ((2023, 22), (2024, 24), (2025, 24))
    validation_races: int = 5
    traffic_file: str = "traffic_2023_2025.zip"
    traffic_sha256: str = "cc9bf09df61cbf49064f450259d188ba82b6b39fbd3773af4321791235186c91"

    @property
    def test_year(self) -> int:
        return self.race_counts[-1][0]


@dataclass(frozen=True)
class CleaningConfig:
    #время круга и каждый из 3 секторов округляются отдельно, поэтому беру допуск 5 мс
    sector_tolerance_s: float = 0.005
    rounding_margin_s: float = 1e-9
    min_peers: int = 5
    #на разных трассах 15 секунд дают разный процент от времени круга
    delay_s: float = 15.0
    delay_fraction: float = 0.20
    review_driver_s: float = 5.0
    review_peers_s: float = 10.0


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 67
    hidden: int = 64
    batch_size: int = 256
    learning_rate: float = 0.002
    max_epochs: int = 80
    patience: int = 10
    beta: float = 0.01
    cpu_threads: int = 1


def seconds_key(seconds: float) -> str:
    """Для совместимости с отчётами записываю 0,5 с как 05, а 0,25 с как 025."""
    value = format(Decimal(str(seconds)), "f").removesuffix(".0")
    if value.startswith("0."):
        return value.replace(".", "")
    return value.replace(".", "_")


@dataclass(frozen=True)
class StudyConfig:
    seeds: tuple[int, ...] = (67, 7, 19, 31, 53)
    min_peers: int = 5
    max_age_laps: float = 1.5
    margin_s: float = 1.0
    error_limit_s: float = 0.5
    driver_number: int = 1
    periods: tuple[str, ...] = ("Начало", "Середина", "Конец")
    missing_speed_track: str = "Las Vegas"
    spread_quantiles: tuple[float, float] = (1 / 3, 2 / 3)
    history_tolerance_s: float = 1e-8

    @property
    def within_pct_column(self) -> str:
        return f"within_{seconds_key(self.error_limit_s)}_pct"

    @property
    def within_column(self) -> str:
        return f"within_{seconds_key(self.error_limit_s)}s"


@dataclass(frozen=True)
class TrafficConfig:
    gap_cap_s: float = 5.0
    close_s: float = 1.0
    max_age_s: float = 10.0


@dataclass(frozen=True)
class TeamConfig:
    leaders: tuple[str, ...] = ("Red Bull Racing", "Ferrari", "Mercedes", "McLaren")
    large_error_s: float = 1.0
    roster_file: str = "openf1_rosters_2025.csv"
    roster_sha256: str = "ef40ac61f8f4e4b16723f23c7ea310e53c9bdd717fa90a9609212589cc77a0f1"

    @property
    def over_column(self) -> str:
        return f"over_{seconds_key(self.large_error_s)}s"


Mode = Literal["direct", "sector"]


@dataclass(frozen=True)
class Experiment:
    modes: tuple[Mode, ...]
    features: dict[str, list[str]]
    labels: dict[str, str]


DATASET = DatasetConfig()
CLEANING = CleaningConfig()
TRAINING = TrainingConfig()
STUDY = StudyConfig()
SEASONS = tuple(year for year, _ in DATASET.race_counts)
SELECTION_METRIC = "val_smooth_l1"
MODES: tuple[Mode, ...] = ("direct", "sector")
METHODS = ("last", "mean3", "linear", *MODES)
LAGS = (1, 2, 3)
SECTORS = [f"duration_sector_{i}" for i in (1, 2, 3)]
TIMES = ["lap_duration", *SECTORS]
KEY = ["year", "session_key", "driver_number", "target_lap"]
DRIVER = KEY[:-1]
LAP = DRIVER + ["lap_number"]
CONTEXT = ["circuit_key", "last_lap", "compound", "tyre_age_at_finish"]
LAPS = [f"lap_duration_prev{k}" for k in LAGS]
SPLITS = [[f"{s}_prev{k}" for s in SECTORS] for k in LAGS]
SECTOR_HISTORY = [col for block in SPLITS for col in block]
INPUTS = CONTEXT + LAPS + SECTOR_HISTORY
LAP_TARGET = "target_lap_duration"
SECTOR_TARGETS = [f"target_{s}" for s in SECTORS]
SPEED_POINTS = ["i1_speed", "i2_speed", "st_speed"]
SPEED = [name for point in SPEED_POINTS for name in (point, f"{point}_change")]
PEERS = ["field_median", "field_change", "gap_to_field"]
STABILITY = ["lap_std", "mean_abs_change"]
TRAFFIC = TrafficConfig()
TEAMS = TeamConfig()
TEAM_KEY = ["session_key", "driver_number"]
LEADERS, OTHERS = "Лидеры", "Остальные"

FRONT = ["front_gap", "front_change", "front_close", "front_missing"]
REAR = ["rear_gap", "rear_change", "rear_close", "rear_missing"]
DRS = ["drs_share", "drs_openings", "drs_change"]
PEDALS = ["full_throttle", "brake_share", "braking_events", "throttle_change", "brake_change"]
TRAFFIC_GROUPS = {"front": FRONT, "rear": REAR, "drs": DRS, "pedals": PEDALS}

FEATURE_STUDY = Experiment(
    modes=MODES,
    features={
        "base": [],
        "speed": SPEED,
        "peers": PEERS,
        "stability": STABILITY,
        "all": SPEED + PEERS + STABILITY,
    },
    labels={
        "base": "База",
        "speed": "Скорости",
        "peers": "Темп соперников",
        "stability": "Стабильность",
        "all": "Все три группы",
    },
)
TRAFFIC_STUDY = Experiment(
    modes=("sector",),
    features={
        "base": PEERS,
        **{key: PEERS + group for key, group in TRAFFIC_GROUPS.items()},
        "traffic": PEERS + FRONT + REAR,
        "all": PEERS + FRONT + REAR + DRS + PEDALS,
    },
    labels={
        "base": "Темп соперников",
        "front": "Интервал впереди",
        "rear": "Интервал позади",
        "drs": "DRS",
        "pedals": "Газ и торможение",
        "traffic": "Оба интервала",
        "all": "Все четыре группы",
    },
)
MODELS = {"direct": "Прямая сеть", "sector": "Секторная сеть"}
