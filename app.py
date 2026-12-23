"""Дашборд проекта «Пожар или помеха» (Streamlit).

Запуск: streamlit run app.py  (или start_dashboard.bat в Windows).
Расчёты выполняют те же модули, что и основной проект, поэтому при исходных
параметрах числа совпадают с отчётом.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    confusion_matrix,
    f1_score,
    silhouette_score,
)
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import classify
import clustering
import config as c
import dataset
import events
import rules

INK, MUTED = "#18242e", "#5c6a75"
BLUE, ORANGE, GRAY = "#257de0", "#c2410c", "#aab4bc"
PALETTE = ["#6a4ce2", "#f2a600", "#ee7fac", "#008a17", "#ec4647", "#888888", "#257de0", "#f47230"]
PARAMS = {
    "depth": "глубина",
    "k": "соседей",
    "c": "C",
    "neurons": "нейронов",
    "alpha": "α",
    "trees": "деревьев",
    "leaf": "записей в листе",
}
DAYS = {
    "2023-07-10": "10 июля",
    "2023-07-11": "11 июля",
    "2023-07-12": "12 июля",
    "2023-07-13": "13 июля (тест)",
}


# --- Загрузка данных: результаты хранятся в памяти, повторно файлы не читаются ---
@st.cache_data(show_spinner="Читаю подготовленные данные...")
def ticks() -> pd.DataFrame:
    """Подготовленная таблица; если её нет, выполняется этап prepare."""
    if not (c.WORK / "ticks.parquet").exists():
        c.WORK.mkdir(exist_ok=True)
        c.RESULTS.mkdir(exist_ok=True)
        dataset.prepare()
    return dataset.load_ticks()


@st.cache_data(show_spinner="Читаю исходную таблицу (248 502 строки)...")
def raw_ticks() -> pd.DataFrame:
    """Максимум по датчикам на каждый такт до очистки и признак «застывших» показаний."""
    raw = dataset.load_raw()
    raw["frozen"] = dataset.frozen_rows(raw)
    groups = raw.groupby("tick")
    table = groups[list(c.CHANNELS)].max()
    table["frozen"] = groups["frozen"].mean() > 0.5
    return table


@st.cache_data
def result(name: str) -> pd.DataFrame:
    """Готовая таблица из папки results."""
    return pd.read_csv(c.RESULTS / name)


@st.cache_resource(show_spinner="Загружаю модель...")
def model():
    """Обученная нейросеть, выбранная в отчёте."""
    return classify.load_model()


# --- Общие элементы оформления ---
def num(value: float, digits: int = 2) -> str:
    """Число с десятичной запятой."""
    return f"{value:.{digits}f}".replace(".", ",")


def show(fig: go.Figure, height: int = 420, top: int = 40, legend_y: float = 1.12) -> None:
    """Единый вид графиков."""
    fig.update_layout(
        height=height,
        margin={"l": 10, "r": 10, "t": top, "b": 10},
        separators=", ",
        font={"size": 15, "color": INK},
        plot_bgcolor="white",
        legend={"orientation": "h", "y": legend_y, "x": 0, "itemsizing": "constant"},
    )
    fig.update_xaxes(gridcolor="#e7e7e7", zeroline=False)
    fig.update_yaxes(gridcolor="#e7e7e7", zeroline=False)
    st.plotly_chart(fig, width="stretch")


def mark_events(fig: go.Figure, day: pd.DataFrame, rows: int = 1) -> None:
    """Закрашивает на графике времени опыты: оранжевый — пожар, синий — помеха."""
    for _, event in day[day["y"] > 0].groupby("experiment"):
        name = c.CLASSES[int(event["y"].iloc[0])]
        for row in range(1, rows + 1):
            fig.add_vrect(
                x0=event.index[0],
                x1=event.index[-1],
                fillcolor=c.CLASS_COLOR[name],
                opacity=0.25,
                line_width=0,
                row=row,
                col=1,
            )
        fig.add_annotation(
            x=event.index[len(event) // 2],
            y=1.0,
            yref="paper",
            yanchor="bottom",
            text=c.SCENARIO_RU[event["scenario"].iloc[0]],
            showarrow=False,
            textangle=-30,
            font={"size": 12, "color": ORANGE if name == "Пожар" else "#1b64be"},
        )


def with_gaps(table: pd.DataFrame) -> pd.DataFrame:
    """Восстанавливает пропуски во времени, чтобы линия на графике прерывалась."""
    return table.reindex(pd.date_range(table.index[0], table.index[-1], freq=c.TICK))


# --- Страницы ---
def page_overview() -> None:
    st.title("Пожар или помеха?")
    st.write(
        "Девять датчиков в промышленном цехе передают показания каждые 10 секунд. "
        "Проект определяет по ним состояние цеха: **фон**, **помеха** или **пожар**."
    )
    table = ticks()
    splits = result("splits.csv").set_index("split")["f1"]
    scan = result("events_scan.csv").set_index("k")
    a, b, d, e = st.columns(4)
    a.metric("Строк в исходной таблице", "248 502")
    b.metric("Из них не измерения", "38 785", help="«Застывшие» показания после опытов")
    d.metric("Macro-F1 при честной проверке", num(splits["целые опыты"]))
    e.metric("Найдено пожаров", f"{int(scan.loc[9, 'fires_found'])} из 17", help="k = 9, 90 секунд")

    st.subheader("Отклик датчиков на каждый вид опыта")
    columns = [f"d_{ch}_max" for ch in c.CHANNELS]
    spread = table.loc[table["y"] == 0, columns].std()
    order = c.FIRE_SCENARIOS + [
        s for s in c.SCENARIO_RU if s not in [*c.FIRE_SCENARIOS, "Background"]
    ]
    profile = (table[table["y"] > 0].groupby("scenario")[columns].mean() / spread).loc[order]
    names = [f"{'🔥' if s in c.FIRE_SCENARIOS else '⚙️'} {c.SCENARIO_RU[s]}" for s in order]
    fig = px.imshow(
        profile.to_numpy(),
        x=[c.CHANNEL_RU[ch] for ch in c.CHANNELS],
        y=names,
        color_continuous_scale=[BLUE, "#efefef", "#f47230"],
        zmin=-6,
        zmax=6,
        text_auto=".1f",
        aspect="auto",
    )
    fig.update_coloraxes(showscale=False)
    show(fig, 520)
    st.caption(
        "Число показывает, на сколько стандартных отклонений фона изменилось показание. "
        "🔥 – пожар, ⚙️ – помеха. Сварка и дым-машина дают частицы, как и пожар."
    )


def page_data() -> None:
    st.title("Данные и очистка")
    left, right = st.columns([1, 2])
    day = left.selectbox("День", list(DAYS), format_func=DAYS.get)
    chosen = right.multiselect(
        "Датчики", list(c.CHANNELS), ["PM05", "CO"], format_func=c.CHANNEL_RU.get
    )
    left, right = st.columns([1, 2])
    cleaned = left.toggle("Удалить «застывшие» показания", value=True)
    logarithm = right.toggle("Логарифмическая шкала", value=True)
    if not chosen:
        st.info("Выберите хотя бы один датчик.")
        return
    raw = raw_ticks()
    raw = raw[raw.index.strftime("%Y-%m-%d") == day]
    shown = raw[~raw["frozen"]] if cleaned else raw
    table = ticks()
    marked = table[table["day"] == day]
    line = with_gaps(shown)
    fig = make_subplots(rows=len(chosen), cols=1, shared_xaxes=True, vertical_spacing=0.05)
    for i, ch in enumerate(chosen, start=1):
        # Нули на логарифмической шкале не показать, поэтому к газам и частицам прибавлена 1.
        shift = 1 if logarithm and ch in c.LOG_CHANNELS else 0
        fig.add_scatter(
            x=line.index,
            y=line[ch] + shift,
            line={"color": INK, "width": 1.3},
            name=c.CHANNEL_RU[ch],
            showlegend=False,
            row=i,
            col=1,
        )
        fig.update_yaxes(title_text=c.CHANNEL_RU[ch], row=i, col=1)
        if logarithm and ch in c.LOG_CHANNELS:
            fig.update_yaxes(type="log", row=i, col=1)
    mark_events(fig, marked, rows=len(chosen))
    show(fig, 190 * len(chosen) + 180, top=95)
    st.caption("Оранжевый – пожар, синий – помеха. Показан максимум по девяти датчикам.")
    frozen = raw["frozen"].sum() / 6
    st.write(
        f"За этот день «застывших» показаний: **{frozen:.0f} мин**. Все датчики повторяют одно "
        "и то же значение, чего при настоящих измерениях не бывает. Отключите очистку, чтобы "
        "увидеть ровные участки после опытов."
    )


@st.cache_data(show_spinner="Кластеризация...")
def cluster(channels: tuple, method: str, k: int, q: float) -> tuple:
    """Кластеризация тактов опытов по выбранным каналам."""
    table = ticks()
    part = table[table["y"] > 0]
    # Одна компонента не даёт плоского графика, поэтому берётся не меньше двух.
    z, pca = clustering.reduce(part, channels, 0.9)
    if z.shape[1] < 2:
        z, pca = clustering.reduce(part, channels, 2)
    if method == "K-Means":
        labels = KMeans(k, n_init=10, random_state=c.SEED).fit_predict(z)
    elif method == "Иерархический (Уорд)":
        labels = AgglomerativeClustering(k).fit_predict(z)
    else:
        dist = NearestNeighbors(n_neighbors=10).fit(z).kneighbors(z)[0][:, -1]
        labels = DBSCAN(eps=float(np.quantile(dist, q)), min_samples=10).fit_predict(z)
    inside = labels >= 0
    score = np.nan
    if len(set(labels[inside])) > 1:
        score = silhouette_score(z[inside], labels[inside])
    return z[:, :2], pca.explained_variance_ratio_, labels, score


@st.cache_data(show_spinner="Считаю силуэт для разных k...")
def silhouettes(channels: tuple) -> pd.DataFrame:
    """Силуэт K-Means для k = 2…10."""
    return pd.DataFrame(
        [{"k": k, "s": cluster(channels, "K-Means", k, 0.9)[3]} for k in range(2, 11)]
    )


def page_clusters() -> None:
    st.title("Кластеризация опытов без меток")
    channels = tuple(
        st.multiselect(
            "Каналы, по которым ищутся группы",
            list(c.CHANNELS),
            list(c.CHANNELS),
            format_func=c.CHANNEL_RU.get,
        )
    )
    left, right = st.columns(2)
    method = left.radio("Метод", ["K-Means", "Иерархический (Уорд)", "DBSCAN"], horizontal=True)
    k, q = 3, 0.9
    if method == "DBSCAN":
        q = right.slider("Радиус eps (квантиль расстояния до 10-го соседа)", 0.5, 0.98, 0.9, 0.01)
    else:
        k = right.slider("Число кластеров k", 2, 8, 3)
    if len(channels) < 2:
        st.info("Выберите хотя бы два канала.")
        return
    z, share, labels, score = cluster(channels, method, k, q)
    table = ticks()
    part = table[table["y"] > 0]
    a, b, d = st.columns(3)
    a.metric("Кластеров", int(labels.max() + 1))
    b.metric("Силуэт", "–" if np.isnan(score) else num(score))
    d.metric(
        "Совпадение с классами (ARI)",
        num(adjusted_rand_score(part["y"], labels)),
        help="1 – кластеры совпадают с делением на пожар и помеху, 0 – как случайные",
    )
    names = np.where(labels < 0, "шум", "кластер " + pd.Series(labels + 1).astype(str))
    order = sorted(set(names), key=lambda s: (s == "шум", len(s), s))
    colors = {n: GRAY if n == "шум" else PALETTE[i % 8] for i, n in enumerate(order)}
    fig = make_subplots(cols=2, subplot_titles=("Истинные классы", method), shared_yaxes=True)
    for y in (1, c.FIRE):
        m = (part["y"] == y).to_numpy()
        fig.add_scattergl(
            x=z[m, 0],
            y=z[m, 1],
            mode="markers",
            name=c.CLASSES[y],
            row=1,
            col=1,
            marker={"size": 4, "opacity": 0.6, "color": c.CLASS_COLOR[c.CLASSES[y]]},
        )
    for n in order:
        m = names == n
        fig.add_scattergl(
            x=z[m, 0],
            y=z[m, 1],
            mode="markers",
            name=n,
            row=1,
            col=2,
            showlegend=len(order) < 10,
            marker={"size": 4, "opacity": 0.6, "color": colors[n]},
        )
    fig.update_xaxes(title_text=f"PC1 ({share[0] * 100:.0f} % дисперсии)")
    fig.update_yaxes(title_text=f"PC2 ({share[1] * 100:.0f} %)", col=1)
    show(fig, 500, legend_y=-0.22)

    left, right = st.columns(2)
    with left:
        st.subheader("Что попало в кластеры")
        content = pd.crosstab(part["scenario"].map(c.SCENARIO_RU), names, normalize="index")
        order_ru = [c.SCENARIO_RU[s] for s in c.SCENARIO_RU if s != "Background"]
        fig = px.imshow(
            content.loc[order_ru, order[:12]] * 100,
            text_auto=".0f",
            aspect="auto",
            color_continuous_scale=["white", BLUE],
            labels={"x": "", "y": ""},
        )
        fig.update_coloraxes(showscale=False)
        show(fig, 430)
        st.caption("Доля тактов опыта в каждом кластере, %. Первые четыре строки – пожары.")
    with right:
        st.subheader("Как выбрать k")
        scan = silhouettes(channels)
        fig = px.line(scan, x="k", y="s", markers=True, labels={"s": "Силуэт", "k": "k"})
        fig.update_traces(line_color=BLUE, marker_size=9)
        show(fig, 430)
        st.caption("Силуэт K-Means: чем выше, тем чётче разделены кластеры.")


@st.cache_data(show_spinner="Ищу правила...")
def mined(quantile: float, support: float, confidence: float) -> pd.DataFrame:
    return rules.mine(ticks(), quantile, support, confidence)[0]


def page_rules() -> None:
    st.title("Ассоциативные правила")
    st.write("Правила найдены на первых трёх днях и проверены на четвёртом.")
    a, b, d = st.columns(3)
    quantile = a.slider("Показание «выросло», если выше … % фона", 90.0, 99.5, 99.0, 0.5)
    support = b.slider("Минимальная поддержка, %", 0.3, 5.0, 0.5, 0.1)
    confidence = d.slider("Минимальная достоверность, %", 40, 95, 60, 5)
    found = mined(quantile / 100, support / 100, confidence / 100)
    if found.empty:
        st.info("При таких порогах правил нет. Уменьшите поддержку или достоверность.")
        return
    st.metric("Найдено правил", len(found))
    chart = found.sort_values("confidence").tail(15)
    label = chart["if"] + " → " + chart["then"].str.lower()
    fig = go.Figure()
    for x, y, t in zip(chart["confidence"] * 100, chart["test_confidence"] * 100, label):
        if not np.isnan(y):
            fig.add_scatter(
                x=[x, y],
                y=[t, t],
                mode="lines",
                line={"color": "#c2c2c2", "width": 3},
                showlegend=False,
                hoverinfo="skip",
            )
    fig.add_scatter(
        x=chart["confidence"] * 100,
        y=label,
        mode="markers",
        name="обучающие дни",
        marker={"size": 13, "color": BLUE},
    )
    fig.add_scatter(
        x=chart["test_confidence"] * 100,
        y=label,
        mode="markers",
        name="новый день",
        marker={"size": 13, "color": ORANGE, "symbol": "diamond"},
    )
    fig.update_xaxes(title_text="Достоверность, %", range=[-3, 103])
    show(fig, 130 + 34 * len(chart))
    st.caption(
        "Чем ближе ромб к кругу, тем надёжнее правило. Нет ромба – на новом дне "
        "такое сочетание не встретилось."
    )
    st.dataframe(
        pd.DataFrame(
            {
                "Если": found["if"],
                "То": found["then"],
                "Поддержка, %": (found["support"] * 100).round(2),
                "Достоверность, %": (found["confidence"] * 100).round(0),
                "Подъём": found["lift"].round(1),
                "Опытов": found["experiments"],
                "Новый день, %": [
                    "–" if np.isnan(v) else f"{v * 100:.0f}" for v in found["test_confidence"]
                ],
                "Тактов в новом дне": found["test_hits"],
            }
        ),
        hide_index=True,
        width="stretch",
    )


def build(name: str, p: dict):
    """Создаёт модель с параметрами, выбранными на странице."""
    if name == "Дерево решений":
        return DecisionTreeClassifier(
            max_depth=p["depth"], min_samples_leaf=20, class_weight="balanced", random_state=c.SEED
        )
    if name == "Случайный лес":
        return RandomForestClassifier(
            p["trees"],
            min_samples_leaf=p["leaf"],
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=c.SEED,
        )
    core = {
        "Наивный Байес": lambda: GaussianNB(priors=[1 / 3] * 3, var_smoothing=0.1),
        "kNN": lambda: KNeighborsClassifier(p["k"], weights="distance"),
        "Логистическая регрессия": lambda: LogisticRegression(
            C=p["c"], max_iter=1000, class_weight="balanced"
        ),
        "Нейросеть (MLP)": lambda: MLPClassifier(
            (p["neurons"],),
            alpha=p["alpha"],
            early_stopping=True,
            max_iter=60,
            random_state=c.SEED,
        ),
    }[name]()
    return make_pipeline(StandardScaler(), core)


@st.cache_data(show_spinner="Обучаю модель: 11 запусков, до минуты...")
def train(name: str, params: dict, kind: str) -> dict:
    """Проверяет модель двумя способами и обучает её для тестового дня."""
    table = ticks()
    fit, test = table[~table["test"]], table[table["test"]]
    columns = dataset.feature_names(kind)
    estimator = build(name, params)
    random = StratifiedKFold(5, shuffle=True, random_state=c.SEED)
    grouped = StratifiedGroupKFold(5, shuffle=True, random_state=c.SEED)
    out = {}
    for label, cv in (("random", random), ("grouped", grouped)):
        out[label] = cross_val_score(
            estimator,
            fit[columns],
            fit["y"],
            groups=fit["group"] if label == "grouped" else None,
            cv=cv,
            scoring="f1_macro",
        )
    pred = estimator.fit(fit[columns], fit["y"]).predict(test[columns])
    out["test"] = f1_score(test["y"], pred, average="macro")
    out["matrix"] = confusion_matrix(test["y"], pred)
    out["fire"] = pd.Series(pred == c.FIRE, index=test.index).groupby(test["scenario"]).mean()
    return out


def page_models() -> None:
    st.title("Модели классификации")
    ready, own = st.tabs(["Сравнение из отчёта", "Обучить свою модель"])
    with ready:
        t = result("models.csv")
        t = t[t["model"] != "Константа"].sort_values("cv_f1")
        fig = go.Figure()
        fig.add_scatter(
            x=t["cv_f1"],
            y=t["model"],
            mode="markers",
            name="проверка по целым опытам ± σ",
            error_x={"array": t["cv_std"], "color": BLUE},
            marker={"size": 14, "color": BLUE},
        )
        fig.add_scatter(
            x=t["test_f1"],
            y=t["model"],
            mode="markers",
            name="новый день",
            marker={"size": 14, "color": ORANGE, "symbol": "diamond"},
        )
        fig.update_xaxes(title_text="macro-F1", range=[0.4, 1])
        show(fig, 430)
        st.caption(
            "Выбрана нейросеть: лучший результат при проверке по целым опытам. Новый день "
            "в выборе не участвовал. Разброс больше разницы между моделями."
        )
    with own:
        left, right = st.columns([1, 2])
        with left:
            name = st.selectbox(
                "Модель",
                [
                    "Дерево решений",
                    "Наивный Байес",
                    "kNN",
                    "Логистическая регрессия",
                    "Нейросеть (MLP)",
                    "Случайный лес",
                ],
            )
            kind = st.selectbox(
                "Признаки",
                ["all", "dynamic", "level"],
                format_func={
                    "all": "все 60",
                    "dynamic": "только динамика (40)",
                    "level": "только уровни (20)",
                }.get,
            )
            p = {}
            if name == "Дерево решений":
                p["depth"] = st.slider("Глубина дерева", 1, 15, 3)
            elif name == "kNN":
                p["k"] = st.slider("Число соседей", 1, 101, 5, 2)
            elif name == "Логистическая регрессия":
                p["c"] = st.select_slider("C (меньше – проще модель)", [0.001, 0.01, 0.1, 1, 10])
            elif name == "Нейросеть (MLP)":
                p["neurons"] = st.slider("Нейронов в слое", 4, 128, 32, 4)
                p["alpha"] = st.select_slider("Регуляризация α", [0.001, 0.01, 0.1, 1.0, 10.0], 1.0)
            elif name == "Случайный лес":
                p["trees"] = st.slider("Деревьев", 20, 200, 60, 20)
                p["leaf"] = st.slider("Минимум записей в листе", 1, 50, 10)
            if st.button("Обучить", type="primary"):
                st.session_state["run"] = (name, p, kind)
        with right:
            if "run" not in st.session_state:
                st.info("Выберите модель и параметры слева и нажмите «Обучить».")
                return
            name, p, kind = st.session_state["run"]
            r = train(name, p, kind)
            st.markdown(
                f"**{name}**, {', '.join(f'{PARAMS[k]} = {v}' for k, v in p.items()) or 'без параметров'}"
            )
            a, b, d = st.columns(3)
            a.metric("Случайные строки", num(r["random"].mean()))
            b.metric(
                "Целые опыты",
                num(r["grouped"].mean()),
                f"± {num(r['grouped'].std())}",
                delta_color="off",
                delta_arrow="off",
            )
            d.metric("Новый день", num(r["test"]))
            st.caption(
                "macro-F1. Первая цифра завышена: один опыт попадает и в обучение, и в проверку. "
                "Здесь одно разбиение на пять блоков, в отчёте – среднее по трём, поэтому "
                "значения немного отличаются."
            )
            share = r["matrix"] / r["matrix"].sum(axis=1, keepdims=True)
            fig = px.imshow(
                share,
                x=c.CLASSES,
                y=c.CLASSES,
                color_continuous_scale=["white", BLUE],
                zmin=0,
                zmax=1,
                labels={"x": "Ответ модели", "y": "На самом деле"},
                aspect="auto",
            )
            fig.update_traces(
                text=[
                    [f"{n} ({s * 100:.0f} %)" for n, s in zip(*row)]
                    for row in zip(r["matrix"], share)
                ],
                texttemplate="%{text}",
            )
            fig.update_coloraxes(showscale=False)
            show(fig, 340)
            fire = r["fire"].sort_values()
            colors = [ORANGE if s in c.FIRE_SCENARIOS else BLUE for s in fire.index]
            fig = go.Figure(
                go.Bar(
                    x=fire * 100,
                    y=[c.SCENARIO_RU[s] for s in fire.index],
                    orientation="h",
                    marker_color=colors,
                    texttemplate="%{x:.0f} %",
                )
            )
            fig.update_xaxes(title_text="Доля тактов с ответом «пожар», %", range=[0, 108])
            show(fig, 330)
            st.caption("Новый день. Оранжевый – настоящий пожар, синий – должно быть 0 %.")


@st.cache_data
def predictions(threshold: float | None) -> pd.DataFrame:
    """Решения модели, для которой каждый день был незнакомым."""
    table = ticks()[["y", "experiment", "scenario", "day"]].copy()
    prob = pd.read_parquet(c.WORK / "day_probabilities.parquet")
    table["p_fire"] = prob["p_fire"]
    if threshold is None:
        table["pred"] = prob.to_numpy().argmax(axis=1)
    else:
        table["pred"] = np.where(prob["p_fire"] >= threshold, c.FIRE, 0)
    return table


@st.cache_data(show_spinner="Пересчитываю тревоги...")
def alarm_scan(threshold: float | None) -> pd.DataFrame:
    table = predictions(threshold)
    return pd.DataFrame([events.evaluate(table, k)[0] for k in range(1, 19)])


def page_alarm() -> None:
    st.title("Правило подтверждения тревоги")
    st.write(
        "Тревога подаётся, если **k** записей подряд отнесены к пожару. "
        "Это то же правило, что и в имитационной модели по МКМ."
    )
    a, b = st.columns(2)
    k = a.slider("Порог подтверждения k (одна запись – 10 секунд)", 1, 18, 9)
    own = b.toggle("Задать порог вероятности пожара")
    threshold = b.slider("Порог вероятности", 0.05, 0.95, 0.5, 0.05) if own else None
    table = predictions(threshold)
    summary, detail = events.evaluate(table, k)
    a, b, d, e = st.columns(4)
    a.metric("Пожаров найдено", f"{summary['fires_found']} из {summary['fires']}")
    b.metric("Задержка, медиана", f"{num(summary['delay_median_min'], 1)} мин")
    d.metric("Помех принято за пожар", f"{summary['nuisances_as_fire']} из {summary['nuisances']}")
    e.metric("Ложных тревог на фоне в сутки", num(summary["background_alarms_per_day"], 1))

    scan = alarm_scan(threshold)
    titles = ("Ложных тревог на фоне в сутки", "Помех принято за пожар", "Задержка, мин")
    fig = make_subplots(cols=3, subplot_titles=titles)
    for i, column in enumerate(
        ("background_alarms_per_day", "nuisances_as_fire", "delay_median_min"), start=1
    ):
        fig.add_scatter(
            x=scan["k"],
            y=scan[column],
            line={"color": BLUE, "width": 3},
            showlegend=False,
            row=1,
            col=i,
        )
        fig.add_scatter(
            x=[k],
            y=[scan.loc[k - 1, column]],
            mode="markers",
            showlegend=False,
            marker={"size": 14, "color": ORANGE},
            row=1,
            col=i,
        )
        fig.update_yaxes(rangemode="tozero", row=1, col=i)
    fig.update_xaxes(title_text="k")
    show(fig, 300)

    day = st.selectbox("День", list(DAYS), index=3, format_func=DAYS.get)
    part = table[table["day"] == day]
    alarm = pd.Series(events.confirmed(part["pred"] == c.FIRE, k), index=part.index)
    # Ночные часы без опытов не показываются: от часа до первого опыта до двух после последнего.
    times = part.index[part["y"] > 0]
    shown = slice(times[0] - pd.Timedelta("1h"), times[-1] + pd.Timedelta("2h"))
    part, alarm = part.loc[shown], alarm.loc[shown]
    line = with_gaps(part)
    fig = go.Figure()
    fig.add_scatter(
        x=line.index, y=line["p_fire"], line={"color": INK, "width": 1.2}, name="вероятность пожара"
    )
    on = alarm.index[alarm]
    fig.add_scatter(
        x=on,
        y=[1.06] * len(on),
        mode="markers",
        name="тревога",
        marker={"symbol": "square", "size": 7, "color": "#dc3c3d"},
    )
    mark_events(fig, part)
    fig.update_yaxes(range=[0, 1.12], title_text="Вероятность пожара")
    show(fig, 460, top=95, legend_y=-0.2)
    st.caption("Оранжевый фон – пожар, синий – помеха, красные метки сверху – тревога включена.")
    with st.expander("Все 32 опыта"):
        st.dataframe(
            pd.DataFrame(
                {
                    "Опыт": detail["scenario"].map(c.SCENARIO_RU),
                    "Класс": detail["y"].map(lambda y: c.CLASSES[y]),
                    "Длительность, мин": detail["minutes"].round(1),
                    "Тревога": np.where(detail["alarm"], "да", "нет"),
                    "Задержка, мин": detail["delay_min"].round(1),
                }
            ),
            hide_index=True,
            width="stretch",
        )


def page_live() -> None:
    st.title("Проверка модели на новом дне")
    st.write("Выберите опыт и момент времени. Модель этого дня при обучении не видела.")
    table = ticks()
    test = table[table["test"]]
    numbers = list(dict.fromkeys(test["experiment"].dropna().astype(int)))
    names = {
        n: f"{c.SCENARIO_RU[g['scenario'].iloc[0]]}, {g.index[0]:%H:%M}"
        for n, g in test[test["y"] > 0].groupby("experiment")
    }
    left, right = st.columns([1, 2])
    number = left.selectbox("Опыт", numbers, index=numbers.index(27), format_func=names.get)
    event = test[test["experiment"] == number]
    last = max(1, (len(event) - 1) // 6)
    minute = right.slider("Минута от начала опыта", 0, last, min(25, last))
    moment = event.index[0] + pd.Timedelta(minutes=minute)
    row = test.iloc[[test.index.get_indexer([moment], method="nearest")[0]]]
    prob = model().predict_proba(row[dataset.feature_names()])[0]
    decision = c.CLASSES[int(prob.argmax())]
    truth = c.CLASSES[int(row["y"].iloc[0])]
    a, b, d = st.columns(3)
    a.metric("Время", f"{row.index[0]:%H:%M:%S}")
    b.metric("Решение модели", decision)
    d.metric("На самом деле", truth)
    left, right = st.columns(2)
    with left:
        fig = go.Figure(
            go.Bar(
                x=c.CLASSES,
                y=prob * 100,
                marker_color=[c.CLASS_COLOR[n] for n in c.CLASSES],
                texttemplate="%{y:.0f} %",
            )
        )
        fig.update_yaxes(range=[0, 112], title_text="Вероятность, %")
        fig.update_layout(title="Ответ модели")
        show(fig, 400)
    with right:
        columns = [f"d_{ch}_max" for ch in c.CHANNELS]
        spread = table.loc[table["y"] == 0, columns].std()
        value = (row[columns].iloc[0] / spread)[::-1]
        fig = go.Figure(
            go.Bar(
                x=value,
                y=[c.CHANNEL_RU[ch] for ch in c.CHANNELS][::-1],
                orientation="h",
                marker_color=[ORANGE if v > 2 else GRAY for v in value],
            )
        )
        fig.update_xaxes(title_text="Отклонение от фона, σ")
        fig.update_layout(title="Какие датчики выросли")
        show(fig, 400)


PAGES = {
    "Обзор": page_overview,
    "Данные и очистка": page_data,
    "Кластеры": page_clusters,
    "Правила": page_rules,
    "Модели": page_models,
    "Тревога": page_alarm,
    "Проверка модели": page_live,
}


def main() -> None:
    st.set_page_config(page_title="Пожар или помеха", page_icon="🔥", layout="wide")
    st.sidebar.title("🔥 Пожар или помеха")
    page = st.sidebar.radio("Раздел", list(PAGES), label_visibility="collapsed")
    st.sidebar.divider()
    st.sidebar.caption("Проект по Data Mining. Олейников Д. Ю., 7M06108")
    PAGES[page]()


main()
