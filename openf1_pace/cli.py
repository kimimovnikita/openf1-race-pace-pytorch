"""Команда для воспроизведения всего эксперимента."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="OpenF1. Прогноз времени круга по трём предыдущим."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/openf1_2023_2025.pkl"),
        help="путь к выгрузке из проекта (по умолчанию data/openf1_2023_2025.pkl)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs"),
        help="каталог для таблиц, моделей и графиков (по умолчанию outputs)",
    )
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(
            f"Нет файла {args.input}. Распакуйте весь архив проекта и запустите команду "
            "из папки с README.md или укажите путь к файлу через --input."
        )
    if args.output.exists() and not args.output.is_dir():
        parser.error(f"Путь для результатов должен быть папкой: {args.output}")

    from .pipeline import run

    try:
        run(args.input, args.output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
