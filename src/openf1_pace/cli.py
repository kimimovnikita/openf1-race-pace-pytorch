"""Запуск из IDE или через openf1-pace."""

import argparse
import logging
import sys
from pathlib import Path

from .paths import DEFAULT_OUTPUT, DEFAULT_SOURCE
from .pipeline import run


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Прогноз времени круга в Формуле-1")
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_SOURCE, help="Исходная выгрузка OpenF1"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Папка для результатов")
    parser.add_argument(
        "--baseline-only", action="store_true", help="Пропустить сравнение дополнительных признаков"
    )
    args = parser.parse_args(argv)
    if not args.input.is_file():
        parser.error(f"Нет файла {args.input}. Распакуйте весь проект вместе с папкой data.")
    if args.output.exists() and not args.output.is_dir():
        parser.error(f"Путь для результатов должен быть папкой: {args.output}")
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    args = parse_args()
    try:
        run(args.input, args.output, experiments=not args.baseline_only)
    except (OSError, ValueError) as error:
        logging.getLogger(__name__).error("%s", error)
        raise SystemExit(1) from error
