"""Классификация «фон / помеха / пожар»: подбор, сравнение и разбор моделей."""

import json
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

import config as c
import dataset
import style


class BalancedXGB(XGBClassifier):
    """XGBoost, в котором редкие классы получают больший вес."""

    def fit(self, x, y, **kwargs):
        return super().fit(x, y, sample_weight=compute_sample_weight("balanced", y), **kwargs)


def candidates() -> dict[str, tuple]:
    """Модель → (оценщик, сетка гиперпараметров).

    Масштабирование входит в конвейер и обучается только на обучающих блоках.
    """
    scaled = lambda model: make_pipeline(StandardScaler(), model)
    return {
        "Константа": (DummyClassifier(strategy="prior"), {}),
        "Наивный Байес": (
            scaled(GaussianNB(priors=[1 / 3] * 3)),
            {"gaussiannb__var_smoothing": [1e-9, 1e-2, 1e-1]},
        ),
        "kNN": (
            scaled(KNeighborsClassifier(weights="distance")),
            {"kneighborsclassifier__n_neighbors": [5, 25, 75]},
        ),
        "Логистическая регрессия": (
            scaled(LogisticRegression(max_iter=1000, class_weight="balanced")),
            {"logisticregression__C": [0.001, 0.01, 0.1, 1]},
        ),
        "Дерево решений": (
            DecisionTreeClassifier(class_weight="balanced", random_state=c.SEED),
            {"max_depth": [3, 4, 6, 10], "min_samples_leaf": [20, 100]},
        ),
        "Случайный лес": (
            RandomForestClassifier(
                300, class_weight="balanced_subsample", n_jobs=-1, random_state=c.SEED
            ),
            {"min_samples_leaf": [2, 10], "max_features": ["sqrt", 0.3]},
        ),
        "XGBoost": (
            BalancedXGB(subsample=0.7, colsample_bytree=0.5, random_state=c.SEED),
            {"n_estimators": [150, 400], "max_depth": [2, 4], "learning_rate": [0.03, 0.1]},
        ),
        "Нейросеть (MLP)": (
            scaled(MLPClassifier(early_stopping=True, max_iter=60, random_state=c.SEED)),
            {
                "mlpclassifier__hidden_layer_sizes": [(32,), (64, 32)],
                "mlpclassifier__alpha": [1e-3, 1.0],
            },
        ),
    }


def load_model():
    """Загружает обученную модель; при другой версии библиотек обучает её заново."""
    try:
        with warnings.catch_warnings():
            # Небольшое различие версий scikit-learn на результат не влияет.
            warnings.simplefilter("ignore", InconsistentVersionWarning)
            return joblib.load(c.WORK / "model.joblib")
    except Exception as error:  # файл мог быть создан другой версией scikit-learn
        print(f"Модель не загрузилась ({error}), обучаю заново...")
    table = dataset.load_ticks()
    train = table[~table["test"]]
    saved = pd.read_csv(c.RESULTS / "models.csv").set_index("model")
    name = json.loads((c.RESULTS / "best.json").read_text("utf-8"))["best"]
    model = clone(candidates()[name][0]).set_params(**json.loads(saved.loc[name, "params"]))
    model.fit(train[dataset.feature_names()], train["y"])
    joblib.dump(model, c.WORK / "model.joblib", compress=3)
    return model


def folds(train: pd.DataFrame, repeats: int = 3) -> list[tuple]:
    """Разбиения на 5 блоков, в которых опыт целиком лежит в одном блоке.

    Опытов всего 25, и оценка сильно зависит от того, какие из них попали
    в проверку. Поэтому разбиение повторяется трижды и результат усредняется.
    """
    out = []
    for i in range(repeats):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=c.SEED + i)
        out += list(cv.split(train, train["y"], train["group"]))
    return out


def compare_features(train: pd.DataFrame) -> pd.DataFrame:
    """Какой набор признаков лучше переносится на новые опыты."""
    forest = RandomForestClassifier(
        200, min_samples_leaf=10, class_weight="balanced_subsample", n_jobs=-1, random_state=c.SEED
    )
    rows = []
    for kind in ("level", "dynamic", "all"):
        x = train[dataset.feature_names(kind)]
        s = cross_val_score(forest, x, train["y"], cv=folds(train), scoring="f1_macro")
        rows.append({"features": kind, "count": x.shape[1], "f1": s.mean(), "std": s.std()})
    return pd.DataFrame(rows)


def compare_splits(train: pd.DataFrame, model) -> pd.DataFrame:
    """Одна и та же модель при случайном разбиении строк и при разбиении по опытам."""
    x, y = train[dataset.feature_names()], train["y"]
    random = StratifiedKFold(5, shuffle=True, random_state=c.SEED)
    rows = []
    for name, cv in (("случайные строки", random), ("целые опыты", folds(train))):
        s = cross_val_score(model, x, y, cv=cv, scoring="f1_macro")
        rows.append({"split": name, "f1": s.mean(), "std": s.std()})
    return pd.DataFrame(rows)


def plot_models(table: pd.DataFrame, chosen: str) -> None:
    """Macro-F1 моделей: перекрёстная проверка и тестовый день."""
    t = table[table["model"] != "Константа"].sort_values("cv_f1").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.errorbar(
        t["cv_f1"],
        t.index + 0.12,
        xerr=t["cv_std"],
        fmt="o",
        ms=8,
        color="#257de0",
        capsize=3,
        label="перекрёстная проверка по опытам ± σ",
    )
    ax.scatter(
        t["test_f1"], t.index - 0.12, s=70, marker="D", color="#f47230", label="тестовый день"
    )
    ax.set_yticks(t.index, t["model"])
    for tick in ax.get_yticklabels():
        tick.set_fontweight("bold" if tick.get_text() == chosen else "normal")
    ax.tick_params(axis="y", labelcolor=style.INK, length=0)
    ax.set(xlabel="macro-F1", xlim=(0.3, 1))
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.16), ncol=2)
    style.save(fig, "model_comparison")


def plot_confusion(y: pd.Series, pred: np.ndarray, name: str) -> np.ndarray:
    """Матрица ошибок на тестовом дне: число тактов и доля по строке."""
    m = confusion_matrix(y, pred)
    share = m / m.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(
                j,
                i,
                f"{m[i, j]}\n{share[i, j] * 100:.0f} %",
                ha="center",
                va="center",
                color="white" if share[i, j] > 0.55 else style.INK,
            )
    ax.set_xticks(range(3), c.CLASSES)
    ax.set_yticks(range(3), c.CLASSES)
    ax.set(xlabel="Предсказано", ylabel="Истинный класс", title=name)
    ax.grid(False)
    ax.spines[:].set_visible(False)
    style.save(fig, "model_confusion")
    return m


def feature_ru(name: str) -> str:
    """Читаемое имя признака: d_CO_max → «CO: отклонение от фона, макс.»."""
    *kind, channel, stat = name.split("_")
    kinds = {"d": "отклонение от фона", "tr": "изменение за 2 мин"}
    text = kinds[kind[0]] if kind else "уровень"
    return f"{c.CHANNEL_RU[channel]}: {text}, {'макс.' if stat == 'max' else 'среднее'}"


def channel_importance(model, test: pd.DataFrame, repeats: int = 5) -> pd.DataFrame:
    """Перестановочная важность каналов: все признаки канала перемешиваются вместе.

    По отдельности признаки одного канала дублируют друг друга, и их важность
    была бы занижена.
    """
    x, y = test[dataset.feature_names()], test["y"]
    rng = np.random.default_rng(c.SEED)
    full = f1_score(y, model.predict(x), average="macro")
    rows = []
    for ch in c.CHANNELS:
        columns = [name for name in x if name.split("_")[-2] == ch]
        drops = []
        for _ in range(repeats):
            shuffled = x.copy()
            shuffled[columns] = x[columns].to_numpy()[rng.permutation(len(x))]
            drops.append(full - f1_score(y, model.predict(shuffled), average="macro"))
        rows.append({"channel": c.CHANNEL_RU[ch], "drop": np.mean(drops), "std": np.std(drops)})
    return pd.DataFrame(rows).sort_values("drop", ascending=False)


def plot_importance(imp: pd.DataFrame) -> None:
    """Важность каналов на тестовом дне."""
    t = imp[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.barh(t["channel"], t["drop"], color=style.ACCENT, height=0.6)
    ax.set_xlabel("Падение macro-F1 при перемешивании канала")
    ax.tick_params(axis="y", labelcolor=style.INK, length=0)
    ax.grid(axis="y", visible=False)
    style.save(fig, "model_importance")


def tree_rules(train: pd.DataFrame) -> str:
    """Небольшое дерево, которое читается как набор правил."""
    x = train[dataset.feature_names()]
    tree = DecisionTreeClassifier(
        max_depth=3, min_samples_leaf=100, class_weight="balanced", random_state=c.SEED
    ).fit(x, train["y"])
    return export_text(tree, feature_names=[feature_ru(n) for n in x], class_names=c.CLASSES)


def run() -> None:
    """Подбор гиперпараметров, сравнение моделей и проверка на тестовом дне."""
    table = dataset.load_ticks()
    train, test = table[~table["test"]], table[table["test"]]
    x, y = train[dataset.feature_names()], train["y"]
    x_test, y_test = test[dataset.feature_names()], test["y"]

    kinds = compare_features(train)
    kinds.to_csv(c.RESULTS / "feature_sets.csv", index=False)
    print(kinds.round(3).to_string(index=False), flush=True)

    rows, per_class, models = [], [], {}
    for name, (estimator, grid) in candidates().items():
        start = time.perf_counter()
        search = GridSearchCV(estimator, grid, scoring="f1_macro", cv=folds(train))
        search.fit(x, y)
        model = models[name] = search.best_estimator_
        pred = model.predict(x_test)
        best = search.best_index_
        rows.append(
            {
                "model": name,
                "cv_f1": search.cv_results_["mean_test_score"][best],
                "cv_std": search.cv_results_["std_test_score"][best],
                "test_f1": f1_score(y_test, pred, average="macro"),
                "fire_recall": (pred[y_test == c.FIRE] == c.FIRE).mean(),
                "fire_false": (pred[y_test != c.FIRE] == c.FIRE).mean(),
                "params": json.dumps(search.best_params_),
                "seconds": time.perf_counter() - start,
            }
        )
        p, r, f, _ = precision_recall_fscore_support(y_test, pred, zero_division=0)
        per_class += [
            {"model": name, "class": k, "precision": p[i], "recall": r[i], "f1": f[i]}
            for i, k in enumerate(c.CLASSES)
        ]
        print(rows[-1], flush=True)
    result = pd.DataFrame(rows)
    # Модель выбирается по перекрёстной проверке, тестовый день в выборе не участвует.
    chosen = result.loc[result["cv_f1"].idxmax(), "model"]
    model = models[chosen]
    result.to_csv(c.RESULTS / "models.csv", index=False)
    pd.DataFrame(per_class).to_csv(c.RESULTS / "per_class.csv", index=False)
    joblib.dump(model, c.WORK / "model.joblib", compress=3)
    (c.RESULTS / "best.json").write_text(json.dumps({"best": chosen}, ensure_ascii=False), "utf-8")
    print("Выбрана модель:", chosen)

    splits = compare_splits(train, clone(model))
    splits.to_csv(c.RESULTS / "splits.csv", index=False)
    print(splits.round(3).to_string(index=False))
    pred = model.predict(x_test)
    plot_models(result, chosen)
    print(plot_confusion(y_test, pred, chosen))
    by_scenario = pd.crosstab(test["scenario"], pred, normalize="index")
    by_scenario.to_csv(c.RESULTS / "test_by_scenario.csv")
    print(by_scenario.round(2))
    imp = channel_importance(model, test)
    imp.to_csv(c.RESULTS / "importance.csv", index=False)
    plot_importance(imp)
    print(imp.round(3).to_string(index=False))
    text = tree_rules(train)
    (c.RESULTS / "tree_rules.txt").write_text(text, "utf-8")
    print(text)
