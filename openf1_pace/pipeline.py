"""Подготовка данных, обучение моделей и оценка прогнозов."""

from pathlib import Path

from .cleaning import check_pair, clean_examples
from .data import collect_examples, feature_tables, load_bundle, raw_summary
from .evaluation import driver_periods, evaluate, score_sectors
from .features import split_data
from .plots import save_figures
from .training import train_models


def prepare_data(source: Path, directory: Path):
    raw, calendar = load_bundle(source)
    directory.mkdir(parents=True, exist_ok=True)
    print(f"Основных гонок: {len(calendar)}")
    raw_summary(raw, calendar).to_csv(directory / "raw_coverage.csv", index=False)
    examples, coverage, flags = collect_examples(raw, calendar)
    coverage.to_csv(directory / "coverage.csv", index=False)
    flags.to_csv(directory / "lap_flags.csv", index=False)

    laps, sectors = feature_tables(examples)
    lap_clean, sector_clean, lap_audit, window_audit, counts = clean_examples(
        laps, sectors, coverage
    )
    for name, table in [
        ("lap_time_clean", lap_clean),
        ("sector_times_clean", sector_clean),
        ("lap_audit", lap_audit),
        ("window_audit", window_audit),
        ("coverage_clean", counts),
    ]:
        table.to_csv(directory / f"{name}.csv", index=False)

    data = check_pair(lap_clean, sector_clean)
    print(f"Пригодных примеров: {len(data)} из {len(examples)}")
    return data, calendar


def run(source: Path, output: Path):
    data, calendar = prepare_data(source, output / "data")
    train, val, dev, test, splits = split_data(data, calendar)
    splits.to_csv(output / "split.csv", index=False)
    print(splits.to_string(index=False))

    models, histories, epochs = train_models(train, val, dev, output)
    models.save(output / "models")

    results, metrics = evaluate(test, models)
    sector_metrics = score_sectors(test, results)
    driver_mae = driver_periods(results, calendar, driver_number=1)
    results.to_csv(output / "predictions_2025.csv", index=False)
    metrics.to_csv(output / "metrics_2025.csv", index_label="model")
    sector_metrics.to_csv(output / "sector_metrics_2025.csv", index=False)
    driver_mae.to_csv(output / "driver_1_mae_2025.csv")

    save_figures(train, histories, epochs, results, metrics, driver_mae, output / "figures")
    print("\nРезультаты за 2025 год, с")
    print(metrics[["MAE_s", "RMSE_s"]].round(5).to_string())
    print("\nМакс Ферстаппен, MAE в секундах")
    print(driver_mae.round(4).to_string())
    print(f"Результаты сохранены в {output.resolve()}")
    return results, metrics, driver_mae
