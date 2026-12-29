"""Проверка сохранённых секторных сетей на гонках тестового сезона."""

import logging
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from openf1_pace.paths import DEFAULT_OUTPUT, DEFAULT_SOURCE, TRAFFIC_MODELS
from openf1_pace.pipeline import run_prediction

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    run_prediction(DEFAULT_SOURCE, TRAFFIC_MODELS, DEFAULT_OUTPUT / "prediction")
