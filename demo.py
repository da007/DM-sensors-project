"""Демонстрация обученной модели на записи тестового дня.

Использование:
    python demo.py                      — список опытов тестового дня
    python demo.py "2023-07-13 09:15"   — решение модели для указанного момента
"""

import sys

import numpy as np
import pandas as pd

import classify
import config as c
import dataset


def main() -> None:
    table = dataset.load_ticks()
    test = table[table["test"]]
    if len(sys.argv) < 2:
        for _, event in test[test["y"] > 0].groupby("experiment"):
            name = c.SCENARIO_RU[event["scenario"].iloc[0]]
            print(f"{event.index[0]:%Y-%m-%d %H:%M} – {event.index[-1]:%H:%M}  {name}")
        return
    moment = pd.Timestamp(sys.argv[1], tz=test.index.tz)
    row = test.iloc[[test.index.get_indexer([moment], method="nearest")[0]]]
    print(f"Время {row.index[0]:%Y-%m-%d %H:%M:%S}, показания (максимум по цеху):")
    for ch in c.CHANNELS:
        value = row[f"{ch}_max"].iloc[0]
        value = np.expm1(value) if ch in c.LOG_CHANNELS else value
        print(f"  {c.CHANNEL_RU[ch]:16s} {value:9.1f}")
    prob = classify.load_model().predict_proba(row[dataset.feature_names()])[0]
    print("Модель:", ", ".join(f"{n} {p:.2f}" for n, p in zip(c.CLASSES, prob)))
    print("Решение:", c.CLASSES[int(prob.argmax())])
    print("На самом деле:", c.SCENARIO_RU[row["scenario"].iloc[0]])


if __name__ == "__main__":
    main()
