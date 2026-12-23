"""Разведочный анализ: выбросы, распределения, корреляции, ход опытов."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import config as c
import dataset
import style

DIVERGING = LinearSegmentedColormap.from_list("div", ["#257de0", "#efefef", "#f47230"])


def outliers(raw: pd.DataFrame) -> pd.DataFrame:
    """Доля выбросов по правилу 1,5 IQR и какая их часть приходится на опыты."""
    rows = []
    event = raw["scenario_label"] != "Background"
    for ch in c.CHANNELS:
        q1, q3 = raw[ch].quantile([0.25, 0.75])
        out = (raw[ch] < q1 - 1.5 * (q3 - q1)) | (raw[ch] > q3 + 1.5 * (q3 - q1))
        rows.append(
            {
                "channel": c.CHANNEL_RU[ch],
                "median": raw[ch].median(),
                "max": raw[ch].max(),
                "outliers": out.mean(),
                "in_events": event[out].mean(),
            }
        )
    return pd.DataFrame(rows)


def plot_correlation(raw: pd.DataFrame) -> pd.DataFrame:
    """Корреляция Спирмена: устойчива к выбросам и нелинейной связи."""
    corr = raw[list(c.CHANNELS)].corr(method="spearman")
    names = [c.CHANNEL_RU[ch] for ch in corr]
    fig, ax = plt.subplots(figsize=(7.4, 6))
    ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center", fontsize=9)
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    ax.spines[:].set_visible(False)
    style.save(fig, "eda_correlation")
    return corr


def plot_scenarios(table: pd.DataFrame) -> pd.DataFrame:
    """Средний отклик каналов в опытах, в стандартных отклонениях фона."""
    columns = [f"d_{ch}_max" for ch in c.CHANNELS]
    spread = table.loc[table["y"] == 0, columns].std()
    order = c.FIRE_SCENARIOS + [
        s for s in c.SCENARIO_RU if s not in [*c.FIRE_SCENARIOS, "Background"]
    ]
    profile = (table[table["y"] > 0].groupby("scenario")[columns].mean() / spread).loc[order]
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    ax.imshow(profile, cmap=DIVERGING, vmin=-6, vmax=6, aspect="auto")
    for i in range(profile.shape[0]):
        for j in range(profile.shape[1]):
            ax.text(
                j,
                i,
                f"{profile.iloc[i, j]:.1f}".replace(".", ","),
                ha="center",
                va="center",
                fontsize=9,
            )
    ax.axhline(len(c.FIRE_SCENARIOS) - 0.5, color="white", lw=5)
    ax.set_xticks(
        range(len(columns)), [c.CHANNEL_RU[ch] for ch in c.CHANNELS], rotation=35, ha="right"
    )
    ax.set_yticks(range(len(order)), [c.SCENARIO_RU[s] for s in order])
    ax.grid(False)
    ax.spines[:].set_visible(False)
    style.save(fig, "eda_scenarios")
    return profile


def plot_timeline(table: pd.DataFrame) -> None:
    """Ход одного дня: частицы и CO, цветом отмечены пожары и помехи."""
    day = table[(table["day"] == "2023-07-10")].between_time("10:30", "18:30")
    # Пропуски остаются пустыми, чтобы линия не соединяла края перерыва.
    day = day.reindex(pd.date_range(day.index[0], day.index[-1], freq=c.TICK))
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True)
    hours = (day.index - day.index.normalize()).total_seconds() / 3600
    for ax, column, label in zip(axes, ("PM05_max", "CO_max"), ("Частицы 0,5 мкм", "CO, ppm")):
        ax.plot(hours, np.expm1(day[column]) + 1, color=style.INK, lw=1)
        ax.set_yscale("log")
        ax.set_ylabel(label)
        for _, event in day[day["y"] > 0].groupby("experiment"):
            a, b = (hours[day.index.get_loc(event.index[i])] for i in (0, -1))
            name = c.CLASSES[int(event["y"].iloc[0])]
            ax.axvspan(a, b, color=c.CLASS_COLOR[name], alpha=0.3, lw=0)
            if ax is axes[0]:
                ax.text(
                    (a + b) / 2,
                    1.03,
                    c.SCENARIO_RU[event["scenario"].iloc[0]],
                    ha="center",
                    fontsize=9,
                    transform=ax.get_xaxis_transform(),
                )
    axes[1].set_xlabel("Время, ч (10 июля; оранжевый – пожар, синий – помеха)")
    style.save(fig, "eda_timeline")


def run() -> None:
    """Разведочный анализ исходных и подготовленных данных."""
    raw, table = dataset.load_raw(), dataset.load_ticks()
    raw = raw[~dataset.frozen_rows(raw)]
    outliers(raw).to_csv(c.RESULTS / "eda_outliers.csv", index=False)
    plot_correlation(raw).to_csv(c.RESULTS / "eda_correlation.csv")
    plot_scenarios(table).to_csv(c.RESULTS / "eda_scenarios.csv")
    plot_timeline(table)
    print(outliers(raw).round(3).to_string(index=False))
