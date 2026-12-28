"""Графики обучающей выборки, функции потерь и ошибок прогноза."""

from pathlib import Path

import matplotlib
import numpy as np

from .config import LAP_TARGET, SELECTION_METRIC

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {
    "direct": "Прямая сеть",
    "sector": "Сумма секторов",
    "last": "Последний круг",
    "mean3": "Среднее трёх",
    "linear": "Линейная регрессия",
}

COLORS = {
    "direct": "#086476",
    "sector": "#bc422e",
}


def save_plot(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=145, bbox_inches="tight")
    plt.close(fig)


def plot_training_data(train, path):
    diff_train = train[LAP_TARGET] - train["lap_duration_prev1"]
    bounds = diff_train.quantile([0.01, 0.99])
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    axes[0].hist(diff_train[diff_train.between(*bounds)], bins=65, color="#126378")
    axes[0].axvline(0, color="#b3422d", lw=1.2)
    axes[0].set(
        title="Изменение времени круга", xlabel="Текущий минус предыдущий, с", ylabel="Примеры"
    )
    train.compound.value_counts().plot.bar(ax=axes[1], color="#126378", rot=15)
    axes[1].set(title="Состав шин в обучающей части", xlabel="", ylabel="Примеры")
    save_plot(fig, path)


def plot_learning(histories, chosen_epochs, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, mode in zip(axes, ("direct", "sector")):
        curve = histories[mode]
        epoch = chosen_epochs[mode]
        ax.plot(curve.epoch, curve.train_loss, label="Обучение", color="#64748b", ls="--")
        ax.plot(curve.epoch, curve[SELECTION_METRIC], label="Валидация", color=COLORS[mode])
        ax.scatter(
            epoch,
            curve[SELECTION_METRIC].min(),
            color=COLORS[mode],
            zorder=3,
            label=f"Выбрана эпоха {epoch}",
        )
        title = "Прямая сеть · время круга" if mode == "direct" else "Секторная сеть · S1, S2 и S3"
        ax.set(title=title, ylabel="Средний штраф Smooth L1", xlabel="Эпоха")
        ax.legend()
    save_plot(fig, path)


def plot_comparison(results, metrics, path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.35]})
    plot_order = metrics.sort_values("MAE_s", ascending=False)
    for ax, metric in zip(axes[:2], ("MAE_s", "RMSE_s")):
        bars = ax.barh(
            [LABELS[k] for k in plot_order.index],
            plot_order[metric],
            color=[COLORS.get(k, "#93a4b3") for k in plot_order.index],
        )
        ax.bar_label(bars, fmt="%.4f", padding=4)
        ax.set(
            title=metric.split("_")[0] + " полного круга",
            xlabel="Ошибка, с",
            xlim=(0, plot_order[metric].max() * 1.35),
        )
    axes[1].tick_params(labelleft=False)
    for name in ("last", "direct", "sector"):
        e = np.sort((results[name] - results[LAP_TARGET]).abs())
        axes[2].plot(
            e,
            np.arange(1, len(e) + 1) / len(e),
            color=COLORS.get(name, "#8793a0"),
            label=LABELS[name],
        )
    axes[2].set(
        xlim=(0, 1.5),
        ylim=(0, 1.02),
        title="Доля прогнозов в пределах допуска",
        xlabel="Допустимая ошибка, с",
        ylabel="Доля кругов",
    )
    axes[2].legend()
    save_plot(fig, path)


def plot_verstappen(driver_mae, path):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    methods = ["last", "direct", "sector"]
    driver_mae[methods].rename(columns=LABELS).plot.bar(
        ax=ax, rot=0, width=0.76, color=[COLORS.get(m, "#93a4b3") for m in methods]
    )
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.4f", padding=4)
    ax.set(title="Макс Ферстаппен · MAE полного круга в сезоне 2025", xlabel="", ylabel="MAE, с")
    ax.set_ylim(0, driver_mae[methods].max().max() * 1.32)
    ax.legend(ncol=3, loc="upper center", frameon=False)
    save_plot(fig, path)


def save_figures(train, histories, chosen_epochs, results, metrics, driver_mae, directory):
    directory.mkdir(exist_ok=True, parents=True)
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False, "font.size": 11}):
        plot_training_data(train, directory / "01_training_data.png")
        plot_learning(histories, chosen_epochs, directory / "02_learning_curves.png")
        plot_comparison(results, metrics, directory / "03_comparison.png")
        plot_verstappen(driver_mae, directory / "04_verstappen_2025.png")
