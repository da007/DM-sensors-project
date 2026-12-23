"""Ассоциативные правила: какие сочетания показаний указывают на пожар или помеху."""

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

import config as c
import dataset

QUANTILE = 0.99  # канал «повышен», если отклонение выше 99 % фоновых значений
MIN_SUPPORT = 0.005
MIN_CONFIDENCE = 0.6
# Частицы 1 и 2,5 мкм почти повторяют 0,5 мкм, влажность зависит от температуры.
CHANNELS = ["CO2", "CO", "H2", "VOC", "PM05", "SIZE", "TEMP"]


def items(table: pd.DataFrame, thresholds: pd.Series) -> pd.DataFrame:
    """Превращает отклонения каналов в признаки «показание повышено» (да/нет)."""
    high = table[thresholds.index] > thresholds
    high.columns = [f"{c.CHANNEL_RU[name.split('_')[1]]}↑" for name in high]
    for i, name in enumerate(c.CLASSES):
        high[name] = table["y"] == i
    return high


def prune(rules: pd.DataFrame) -> pd.DataFrame:
    """Убирает правило, если более короткое правило не уступает ему по достоверности."""
    keep = []
    for i, row in rules.iterrows():
        shorter = rules[
            (rules["consequents"] == row["consequents"])
            & rules["antecedents"].map(lambda a, full=row["antecedents"]: a < full)
        ]
        if not (shorter["confidence"] >= row["confidence"] - 0.05).any():
            keep.append(i)
    return rules.loc[keep]


def mine(
    table: pd.DataFrame,
    quantile: float = QUANTILE,
    min_support: float = MIN_SUPPORT,
    min_confidence: float = MIN_CONFIDENCE,
) -> tuple[pd.DataFrame, pd.Series]:
    """Ищет правила на обучающих днях и проверяет их на тестовом дне."""
    train, test = table[~table["test"]], table[table["test"]]
    columns = [f"d_{ch}_max" for ch in CHANNELS]
    thresholds = train.loc[train["y"] == 0, columns].quantile(quantile)
    basket, basket_test = items(train, thresholds), items(test, thresholds)

    frequent = apriori(basket, min_support=min_support, use_colnames=True, max_len=4)
    rules = association_rules(frequent, metric="confidence", min_threshold=min_confidence)
    targets = [frozenset([name]) for name in c.CLASSES[1:]]
    rules = rules[
        rules["consequents"].isin(targets)
        & rules["antecedents"].map(lambda a: not a & set(c.CLASSES))
    ]
    rules = prune(rules)

    rows = []
    for _, r in rules.iterrows():
        left, right = list(r["antecedents"]), next(iter(r["consequents"]))
        hit = basket[left].all(axis=1)
        hit_test = basket_test[left].all(axis=1)
        rows.append(
            {
                "if": " и ".join(sorted(left)),
                "then": right,
                "support": r["support"],
                "confidence": r["confidence"],
                "lift": r["lift"],
                # Число опытов показывает, не держится ли правило на одном событии.
                "experiments": train.loc[hit & basket[right], "experiment"].nunique(),
                "test_hits": int(hit_test.sum()),
                "test_confidence": basket_test.loc[hit_test, right].mean(),
            }
        )
    result = pd.DataFrame(rows)
    if len(result):
        result = result.sort_values(["then", "confidence"], ascending=False)
    return result, thresholds


def run() -> None:
    """Поиск правил на обучающих днях (Apriori) и проверка на тестовом дне."""
    result, thresholds = mine(dataset.load_ticks())
    result.to_csv(c.RESULTS / "rules.csv", index=False)
    thresholds.to_csv(c.RESULTS / "rules_thresholds.csv")
    print(len(result), "правил")
    print(result.round(3).to_string(index=False))
