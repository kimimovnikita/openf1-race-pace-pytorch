"""Параметры выборки, обучения и сравнения моделей."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class DatasetConfig:
    filename: str = "openf1_2023_2025.pkl"
    sha256: str = "274759929599037459a2848b057070f573ac0812e550c0805cc2a25c615fc13d"
    race_counts: tuple[tuple[int, int], ...] = ((2023, 22), (2024, 24), (2025, 24))
    validation_races: int = 5

    @property
    def test_year(self) -> int:
        return self.race_counts[-1][0]


@dataclass(frozen=True)
class CleaningConfig:
    # Допуск учитывает округление четырёх независимых отметок времени.
    sector_tolerance_s: float = 0.005
    min_peers: int = 5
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


DATASET = DatasetConfig()
CLEANING = CleaningConfig()
TRAINING = TrainingConfig()
STUDY = StudyConfig()
SEASONS = tuple(year for year, _ in DATASET.race_counts)
SELECTION_METRIC = "val_smooth_l1"
Mode = Literal["direct", "sector"]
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
VARIANTS = {
    "base": [],
    "speed": SPEED,
    "peers": PEERS,
    "stability": STABILITY,
    "all": SPEED + PEERS + STABILITY,
}
NAMES = {
    "base": "База",
    "speed": "Скорости",
    "peers": "Темп соперников",
    "stability": "Стабильность",
    "all": "Все три группы",
}
MODELS = {"direct": "Прямая сеть", "sector": "Секторная сеть"}
