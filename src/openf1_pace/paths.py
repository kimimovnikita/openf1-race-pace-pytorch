"""Пути для исходного проекта и установленного пакета."""

import sysconfig
from pathlib import Path

from .config import DATASET

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[1]

if PACKAGE_DIR.parent.name == "src":
    DATA_DIR = PROJECT_ROOT / "data"
    DEFAULT_OUTPUT = PROJECT_ROOT / "outputs"
else:
    #при установке с --target папка share лежит рядом с пакетом
    relative = Path("share") / "openf1-pace"
    DATA_DIR = PACKAGE_DIR.parent / relative
    if not (DATA_DIR / DATASET.filename).is_file():
        DATA_DIR = Path(sysconfig.get_path("data")) / relative
    DEFAULT_OUTPUT = Path.home() / "openf1-pace" / "outputs"

DEFAULT_SOURCE = DATA_DIR / DATASET.filename
TRAFFIC_MODELS = PROJECT_ROOT / "models" / "traffic"
