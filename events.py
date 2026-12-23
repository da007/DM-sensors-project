"""Оценка на уровне событий: сколько пожаров найдено, как быстро и ценой каких ложных тревог."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

import classify
import config as c
import dataset
import style


def confirmed(signal: pd.Series, k: int) -> np.ndarray:
    """Тревога есть, если последние k тактов подряд отнесены к пожару."""
    # После перерыва в записи счётчик начинается заново.
    gap = signal.index.to_series().diff() > pd.Timedelta("30s")
    run, out = 0, np.zeros(len(signal), bool)
    for i, (s, new) in enumerate(zip(signal, gap)):
        run = (0 if new else run) + 1 if s else 0
        out[i] = run >= k
    return out


def evaluate(table: pd.DataFrame, k: int) -> tuple[dict, pd.DataFrame]:
    """Показатели правила подтверждения с порогом k."""
    alarm = pd.Series(False, index=table.index)
    for _, day in table.groupby("day"):
        alarm[day.index] = confirmed(day["pred"] == c.FIRE, k)
    rows = []
    for number, event in table[table["y"] > 0].groupby("experiment"):
        # Счётчик начинается с начала опыта, чтобы ложная тревога, поданная до него,
        # не засчитывалась как мгновенное обнаружение.
        hit = event.index[confirmed(event["pred"] == c.FIRE, k)]
        rows.append(
            {
                "experiment": int(number),
                "scenario": event["scenario"].iloc[0],
                "y": int(event["y"].iloc[0]),
                "minutes": len(event) / 6,
                "alarm": len(hit) > 0,
                "delay_min": (hit[0] - event.index[0]).total_seconds() / 60 if len(hit) else np.nan,
            }
        )
    events = pd.DataFrame(rows)
    fire, nuisance = events[events["y"] == c.FIRE], events[events["y"] == 1]
    background = alarm[table["y"] == 0]
    # Эпизод ложной тревоги на фоне: начало непрерывного участка тревоги.
    episodes = (background & ~background.shift(fill_value=False)).sum()
    return {
        "k": k,
        "fires": len(fire),
        "fires_found": int(fire["alarm"].sum()),
        "delay_median_min": fire["delay_min"].median(),
        "delay_max_min": fire["delay_min"].max(),
        "nuisances": len(nuisance),
        "nuisances_as_fire": int(nuisance["alarm"].sum()),
        "background_hours": len(background) / 360,
        "background_alarms": int(episodes),
        "background_alarms_per_day": episodes / (len(background) / 8640),
    }, events


def locate_background_alarms(table: pd.DataFrame) -> pd.DataFrame:
    """Ложные такты «пожар» на фоне по дням и их доля рядом с опытами.

    Рядом — от 30 минут до начала опыта (подготовка) до 60 минут после его конца
    (остаточные дым и газы).
    """
    events = table[table["y"] > 0].groupby("experiment")
    spans = [
        (e.index[0] - pd.Timedelta("30min"), e.index[-1] + pd.Timedelta("60min")) for _, e in events
    ]
    wrong = table[(table["y"] == 0) & (table["pred"] == c.FIRE)]
    near = pd.Series([any(a <= t <= b for a, b in spans) for t in wrong.index], index=wrong.index)
    return near.groupby(wrong["day"]).agg(ticks="size", near_events="sum").reset_index()


def plot_tradeoff(scan: pd.DataFrame) -> None:
    """Влияние порога k: ложные тревоги и задержка обнаружения."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for ax, column, title in zip(
        axes,
        ("background_alarms_per_day", "nuisances_as_fire", "delay_median_min"),
        ("Ложных тревог на фоне, в сутки", "Помех, принятых за пожар", "Медианная задержка, мин"),
    ):
        ax.plot(scan["k"], scan[column], color=style.ACCENT, lw=2, marker="o", ms=5)
        ax.set(title=title, xlabel="k, тактов подряд", ylim=(0, None))
        ax.set_xticks(scan["k"])
    style.save(fig, "events_tradeoff")


def run() -> None:
    """Каждый день по очереди служит проверочным; модель обучается на трёх других."""
    table = dataset.load_ticks()
    model = clone(classify.load_model())
    prob = cross_val_predict(
        model,
        table[dataset.feature_names()],
        table["y"],
        groups=table["day"],
        cv=LeaveOneGroupOut(),
        method="predict_proba",
    )
    table["pred"] = prob.argmax(axis=1)
    # Вероятности сохраняются для дашборда: по ним пересчитываются тревоги.
    saved = pd.DataFrame(prob, index=table.index, columns=["p_background", "p_nuisance", "p_fire"])
    saved.to_parquet(c.WORK / "day_probabilities.parquet")
    results = {k: evaluate(table, k) for k in (1, 2, 3, 4, 6, 9, 12)}
    scan = pd.DataFrame([r[0] for r in results.values()])
    scan.to_csv(c.RESULTS / "events_scan.csv", index=False)
    results[6][1].to_csv(c.RESULTS / "events_k6.csv", index=False)
    shares = pd.crosstab(table["scenario"], table["pred"], normalize="index")
    shares.to_csv(c.RESULTS / "events_by_scenario.csv")
    plot_tradeoff(scan)
    print(scan.round(2).to_string(index=False))
    print(results[6][1].round(1).to_string(index=False))
    print(shares.round(2))
    located = locate_background_alarms(table)
    located.to_csv(c.RESULTS / "background_alarms.csv", index=False)
    print(located.to_string(index=False))
