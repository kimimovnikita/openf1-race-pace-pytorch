"""Пути для исходного проекта и установленного пакета."""

import sysconfig
from pathlib import Path

from .config import DATASET

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[1]

if PACKAGE_DIR.parent.name == "src":
    DEFAULT_SOURCE = PROJECT_ROOT / "data" / DATASET.filename
    DEFAULT_OUTPUT = PROJECT_ROOT / "outputs"
else:
    # При установке с --target папка share лежит рядом с пакетом.
    relative = Path("share") / "openf1-pace" / DATASET.filename
    DEFAULT_SOURCE = PACKAGE_DIR.parent / relative
    if not DEFAULT_SOURCE.is_file():
        DEFAULT_SOURCE = Path(sysconfig.get_path("data")) / relative
    DEFAULT_OUTPUT = Path.home() / "openf1-pace" / "outputs"
