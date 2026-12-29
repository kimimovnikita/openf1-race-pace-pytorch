"""Графики обучающей выборки, функции потерь и ошибок прогноза."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .config import LAP_TARGET, MODELS, NAMES, SELECTION_METRIC, VARIANTS, Mode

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


def plot_training_data(train: pd.DataFrame) -> Figure:
    diff_train = train[LAP_TARGET] - train["lap_duration_prev1"]
    bounds = diff_train.quantile([0.01, 0.99])
    fig = Figure(figsize=(12, 3.8))
    axes = fig.subplots(1, 2)
    axes[0].hist(diff_train[diff_train.between(*bounds)], bins=65, color="#126378")
    axes[0].axvline(0, color="#b3422d", lw=1.2)
    axes[0].set(
        title="Изменение времени круга", xlabel="Текущий минус предыдущий, с", ylabel="Примеры"
    )
    train.compound.value_counts().plot.bar(ax=axes[1], color="#126378", rot=15)
    axes[1].set(title="Состав шин в обучающей части", xlabel="", ylabel="Примеры")
    fig.tight_layout()
    return fig


def plot_learning(histories: dict[Mode, pd.DataFrame], chosen_epochs: dict[Mode, int]) -> Figure:
    fig = Figure(figsize=(12, 4))
    axes = fig.subplots(1, 2)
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
    fig.tight_layout()
    return fig


def plot_comparison(results: pd.DataFrame, metrics: pd.DataFrame) -> Figure:
    fig = Figure(figsize=(16, 4.2))
    axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1, 1, 1.35]})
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
    fig.tight_layout()
    return fig


def plot_verstappen(driver_mae: pd.DataFrame) -> Figure:
    fig = Figure(figsize=(11, 4.5))
    ax = fig.subplots()
    methods = ["last", "direct", "sector"]
    driver_mae[methods].rename(columns=LABELS).plot.bar(
        ax=ax, rot=0, width=0.76, color=[COLORS.get(m, "#93a4b3") for m in methods]
    )
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.4f", padding=4)
    ax.set(title="Макс Ферстаппен · MAE полного круга в сезоне 2025", xlabel="", ylabel="MAE, с")
    ax.set_ylim(0, driver_mae[methods].max().max() * 1.32)
    ax.legend(ncol=3, loc="upper center", frameon=False)
    fig.tight_layout()
    return fig


def plot_feature_gains(scores: pd.DataFrame) -> Figure:
    colors = {"direct": "#096979", "sector": "#bd452f"}
    fig = Figure(figsize=(12.8, 4.3))
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    variants = [v for v in VARIANTS if v != "base"]
    limit = max(1.0, scores["gain_ms"].abs().max() * 1.27)
    for ax, (mode, title) in zip(axes, MODELS.items()):
        sample = scores.loc[scores["mode"].eq(mode)]
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e7eb")
        ax.axvline(0, color="#263a4d", linewidth=1)
        for row, name in enumerate(variants):
            gains = sample.loc[sample["variant"].eq(name), "gain_ms"].to_numpy()
            mean = gains.mean()
            ax.barh(row, mean, height=0.56, color=colors[mode], alpha=0.67)
            ax.scatter(
                gains,
                row + np.linspace(-0.15, 0.15, len(gains)),
                s=33,
                color=colors[mode],
                edgecolor="white",
                linewidth=0.9,
                zorder=3,
            )
            sign = 1 if mean >= 0 else -1
            edge = max(0, (sign * gains).max())
            ax.text(
                sign * (edge + 0.035 * limit),
                row,
                f"{mean:+.2f}",
                va="center",
                ha="left" if sign > 0 else "right",
                color="#1e3341",
                fontsize=10,
            )
        ax.set(
            yticks=range(len(variants)),
            yticklabels=[NAMES[v] for v in variants],
            xlim=(-limit, limit),
            ylim=(len(variants) - 0.5, -0.5),
            xlabel="Выигрыш по MAE, мс",
            title=title,
        )
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=6)
    fig.suptitle("Влияние признаков на ошибку прогноза круга · 2025", fontsize=15, weight="bold")
    fig.text(
        0.52,
        0.02,
        "Слева от нуля ошибка выросла, справа — снизилась. Каждая точка соответствует одному seed.",
        ha="center",
        color="#445667",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))

    return fig
