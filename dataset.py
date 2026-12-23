"""Загрузка, проверка качества, очистка и построение признаков."""

import json

import numpy as np
import pandas as pd

import config as c


def load_raw() -> pd.DataFrame:
    """Читает исходную таблицу и приводит время к единому формату (UTC+2, местное)."""
    df = pd.read_csv(c.DATA)
    df["time"] = pd.to_datetime(df["Date"], utc=True).dt.tz_convert("Etc/GMT-2")
    df["tick"] = df["time"].dt.floor(c.TICK)
    return df.rename(columns={column: name for name, column in c.CHANNELS.items()})


def frozen_rows(df: pd.DataFrame) -> pd.Series:
    """Находит «застывшие» показания: все каналы датчика повторяются много раз подряд.

    Реальные измерения шумят, поэтому полное совпадение десяти каналов в течение
    минуты и дольше означает, что новые значения не записывались.
    """
    ordered = df.sort_values(["Sensor_ID", "time"])
    channels = list(c.CHANNELS)
    same = (ordered[channels] == ordered.groupby("Sensor_ID")[channels].shift()).all(axis=1)
    run = (~same).groupby(ordered["Sensor_ID"]).cumsum()
    length = run.groupby([ordered["Sensor_ID"], run]).transform("size")
    return (length >= c.FROZEN_RUN).reindex(df.index)


def quality_report(df: pd.DataFrame) -> dict:
    """Считает проблемы исходных данных, которые исправляет функция clean."""
    background = df["scenario_label"] == "Background"
    is_event = ~background
    return {
        "rows": len(df),
        "columns": df.shape[1] - 2,  # без добавленных столбцов time и tick
        "sensors": df["Sensor_ID"].nunique(),
        "duplicates": int(df.duplicated(["Date", "Sensor_ID"]).sum()),
        "missing_sensor_values": int(df[list(c.CHANNELS)].isna().sum().sum()),
        "frozen_rows": int(frozen_rows(df).sum()),
        "zero_co2": int((df["CO2"] == 0).sum()),
        "unlabeled_events": int((background & (df["anomaly_label"] == 1)).sum()),
        "events_without_class": int((is_event & (df["fire"] == 0) & (df["nuisance"] == 0)).sum()),
        "single_row_experiments": int((df["anomaly_scenario"].value_counts() == 1).sum()),
        "constant_columns": [k for k in df if df[k].nunique(dropna=False) == 1],
    }


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Исправляет разметку и удаляет недостоверные значения.

    * «застывшие» показания после опытов — не измерения, удаляются;
    * CO₂ = 0 физически невозможен (в воздухе около 400 ppm) — это сбой, пропуск;
    * строки с названием «фон», но с меткой аномалии противоречивы — удаляются;
    * класс определяется по названию сценария: у опытов CO и Ethanol исходный
      признак nuisance не заполнен, хотя это помехи;
    * опыт 13 из одной строки — начало опыта 14 с тем же кабелем;
    * под номером 21 записаны два опыта подряд, второму присвоен номер 33.
    """
    df = df[~frozen_rows(df)].copy()
    df["CO2"] = df["CO2"].where(df["CO2"] > 0)
    contradictory = (df["scenario_label"] == "Background") & (df["anomaly_label"] == 1)
    df = df[~contradictory]
    df["experiment"] = df["anomaly_scenario"].replace(13, 14)
    df.loc[df["scenario_label"] == "Green_Waste", "experiment"] = 33
    df["y"] = np.select(
        [df["scenario_label"] == "Background", df["scenario_label"].isin(c.FIRE_SCENARIOS)],
        [0, c.FIRE],
        default=1,
    )
    return df


def make_ticks(df: pd.DataFrame) -> pd.DataFrame:
    """Объединяет девять датчиков в одну строку на каждые 10 секунд.

    Для каждого канала берутся среднее по цеху и максимум: максимум реагирует на
    датчик, ближайший к очагу, среднее устойчивее к сбою одного датчика.
    """
    df = df.copy()
    df[c.LOG_CHANNELS] = np.log1p(df[c.LOG_CHANNELS])
    groups = df.groupby("tick")
    values = groups[list(c.CHANNELS)]
    meta = groups.agg(
        y=("y", "max"),
        experiment=("experiment", "max"),
        sensors=("Sensor_ID", "nunique"),
    )
    # Название сценария — по строкам опыта, если в такте есть и фон, и опыт.
    names = df[df["y"] > 0].groupby("tick")["scenario_label"].first()
    meta["scenario"] = names.reindex(meta.index).fillna("Background")
    table = pd.concat(
        [meta, values.mean().add_suffix("_mean"), values.max().add_suffix("_max")], axis=1
    )
    return table[table["sensors"] >= c.MIN_SENSORS]


def add_dynamics(table: pd.DataFrame) -> pd.DataFrame:
    """Добавляет признаки динамики; используются только прошлые измерения.

    d_…  — отличие от обычного уровня: медианы за предыдущие 30 минут;
    tr_… — изменение за последние 2 минуты.
    """
    names = feature_names("level")
    # Полная сетка времени: сдвиг на n строк всегда равен n тактам, даже после пропуска.
    grid = pd.date_range(table.index[0], table.index[-1], freq=c.TICK)
    level = table[names].reindex(grid)
    base = level.shift(c.BASE_LAG).rolling(c.BASE_WINDOW, min_periods=10).median()
    delta = (level - base).add_prefix("d_").loc[table.index]
    trend = (level - level.shift(c.TREND_LAG)).add_prefix("tr_").loc[table.index]
    out = pd.concat([table, delta, trend], axis=1)
    # В начале записи и сразу после перерыва истории нет, такие такты исключаются.
    return out.dropna(subset=[*delta.columns, *trend.columns])


def add_groups(table: pd.DataFrame) -> pd.DataFrame:
    """Добавляет день и номер группы: опыт вместе со следующим за ним фоном.

    Группа целиком попадает либо в обучение, либо в проверку. Соседние такты почти
    одинаковы, поэтому случайное разбиение строк завысило бы оценку.
    """
    # Опыты 21 и 33 шли без перерыва, поэтому остаются в одной группе.
    table["group"] = table["experiment"].replace(33, 21).ffill().fillna(0).astype(int)
    table["day"] = table.index.strftime("%Y-%m-%d")
    table["test"] = table["day"] == c.TEST_DAY
    return table


def feature_names(kind: str = c.FEATURES) -> list[str]:
    """Имена признаков: level — уровни, dynamic — динамика, all — всё вместе."""
    level = [f"{ch}_{s}" for s in ("mean", "max") for ch in c.CHANNELS]
    dynamic = [f"{p}_{name}" for p in ("d", "tr") for name in level]
    return {"level": level, "dynamic": dynamic, "all": level + dynamic}[kind]


def prepare() -> None:
    """Проверка качества, очистка, объединение датчиков и расчёт признаков."""
    raw = load_raw()
    report = quality_report(raw)
    table = add_groups(add_dynamics(make_ticks(clean(raw))))
    report["ticks"] = len(table)
    table.to_parquet(c.WORK / "ticks.parquet")
    text = json.dumps(report, ensure_ascii=False, indent=2)
    (c.RESULTS / "quality.json").write_text(text, "utf-8")
    counts = pd.crosstab(table["day"], table["y"]).set_axis(c.CLASSES, axis=1)
    counts["Опытов"] = table[table["y"] > 0].groupby("day")["experiment"].nunique()
    counts.to_csv(c.RESULTS / "split.csv")
    print(text, counts, sep="\n")


def load_ticks() -> pd.DataFrame:
    """Читает подготовленную таблицу (создаётся этапом prepare)."""
    return pd.read_parquet(c.WORK / "ticks.parquet")
