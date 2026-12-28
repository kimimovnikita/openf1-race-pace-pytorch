"""Признаки, целевые переменные и параметры обучения."""

SEASONS = (2023, 2024, 2025)
SECTORS = [f"duration_sector_{i}" for i in (1, 2, 3)]
TIMES = ["lap_duration", *SECTORS]
KEY = ["year", "session_key", "driver_number", "target_lap"]
DRIVER = KEY[:3]
LAP = DRIVER + ["lap_number"]
CONTEXT = ["circuit_key", "last_lap", "compound", "tyre_age_at_finish"]

LAPS = [f"lap_duration_prev{k}" for k in (1, 2, 3)]
SPLITS = [[f"{s}_prev{k}" for s in SECTORS] for k in (1, 2, 3)]
INPUTS = CONTEXT + LAPS + sum(SPLITS, [])
LAP_TARGET = "target_lap_duration"
SECTOR_TARGETS = [f"target_{s}" for s in SECTORS]
TOLERANCE = 0.005  # Допустимое расхождение времени круга и суммы секторов в секундах

SEED = 67
HIDDEN = 64
BATCH = 256
RATE = 0.002
MAX_EPOCHS = 80
PATIENCE = 10
BETA = 0.01
SELECTION_METRIC = "val_smooth_l1"
MODES = ("direct", "sector")
METHODS = ("last", "mean3", "linear", *MODES)
