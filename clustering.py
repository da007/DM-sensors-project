"""Поиск структуры без меток: PCA, K-Means, DBSCAN, иерархическая кластеризация."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import config as c
import dataset
import style


def reduce(events: pd.DataFrame, channels=tuple(c.CHANNELS), share=0.9) -> tuple[np.ndarray, PCA]:
    """Стандартизует отклонения от фона и оставляет компоненты с долей дисперсии share."""
    x = StandardScaler().fit_transform(events[[f"d_{ch}_max" for ch in channels]])
    pca = PCA(n_components=share, random_state=c.SEED)
    return pca.fit_transform(x), pca


def scan_k(z: np.ndarray, events: pd.DataFrame) -> pd.DataFrame:
    """Показатели K-Means для k = 2…10."""
    rows = []
    for k in range(2, 11):
        model = KMeans(k, n_init=10, random_state=c.SEED).fit(z)
        rows.append(
            {
                "k": k,
                "inertia": model.inertia_,
                "silhouette": silhouette_score(z, model.labels_),
                "calinski_harabasz": calinski_harabasz_score(z, model.labels_),
                "davies_bouldin": davies_bouldin_score(z, model.labels_),
                "ari_class": adjusted_rand_score(events["y"], model.labels_),
                "ari_scenario": adjusted_rand_score(events["scenario"], model.labels_),
            }
        )
    return pd.DataFrame(rows)


def scan_dbscan(z: np.ndarray, events: pd.DataFrame) -> pd.DataFrame:
    """DBSCAN для нескольких радиусов, взятых по расстоянию до 10-го соседа."""
    dist = NearestNeighbors(n_neighbors=10).fit(z).kneighbors(z)[0][:, -1]
    rows = []
    for q in (0.5, 0.7, 0.8, 0.9, 0.95):
        eps = float(np.quantile(dist, q))
        labels = DBSCAN(eps=eps, min_samples=10).fit_predict(z)
        rows.append(
            {
                "quantile": q,
                "eps": eps,
                "clusters": labels.max() + 1,
                "noise": (labels < 0).mean(),
                "ari_class": adjusted_rand_score(events["y"], labels),
                "ari_scenario": adjusted_rand_score(events["scenario"], labels),
            }
        )
    return pd.DataFrame(rows)


def plot_choice(scan: pd.DataFrame, k: int) -> None:
    """Метод локтя и силуэт."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    for ax, column, title in zip(
        axes, ("inertia", "silhouette"), ("Метод локтя: сумма квадратов", "Коэффициент силуэта")
    ):
        ax.plot(scan["k"], scan[column], color=style.ACCENT, lw=2, marker="o", ms=5)
        ax.axvline(k, color=style.MUTED, lw=1, ls="--")
        ax.set(title=title, xlabel="Число кластеров k")
    style.save(fig, "cluster_choice")


def plot_pca(z: np.ndarray, events: pd.DataFrame, labels: np.ndarray, pca: PCA) -> None:
    """Проекция на две главные компоненты: истинные классы и кластеры."""
    share = pca.explained_variance_ratio_
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharex=True, sharey=True)
    for y in (1, c.FIRE):
        m = (events["y"] == y).to_numpy()
        name = c.CLASSES[y]
        axes[0].scatter(
            z[m, 0], z[m, 1], s=6, alpha=0.5, lw=0, color=c.CLASS_COLOR[name], label=name
        )
    palette = [
        "#6a4ce2",
        "#f2a600",
        "#ee7fac",
        "#008a17",
        "#ec4647",
        "#888888",
        "#257de0",
        "#f47230",
        "#00b894",
        "#191919",
    ]
    for i in range(labels.max() + 1):
        m = labels == i
        axes[1].scatter(z[m, 0], z[m, 1], s=6, alpha=0.5, lw=0, color=palette[i])
        # Подпись у медианы кластера, чтобы номер читался без цвета.
        axes[1].text(
            *np.median(z[m, :2], axis=0), str(i + 1), fontsize=13, fontweight="bold", ha="center"
        )
    axes[0].legend(markerscale=3)
    axes[0].set_title("Истинные классы")
    axes[1].set_title("Кластеры K-Means")
    for ax in axes:
        ax.set_xlabel(f"PC1 ({share[0] * 100:.0f} % дисперсии)")
    axes[0].set_ylabel(f"PC2 ({share[1] * 100:.0f} %)")
    style.save(fig, "cluster_pca")


def plot_dendrogram(events: pd.DataFrame) -> pd.DataFrame:
    """Иерархическая кластеризация опытов по их среднему отклику (метод Уорда)."""
    columns = [f"d_{ch}_max" for ch in c.CHANNELS]
    profile = events.groupby("experiment")[columns].mean()
    info = events.groupby("experiment")[["scenario", "y"]].first()
    tree = linkage(StandardScaler().fit_transform(profile), method="ward")
    names = [c.SCENARIO_RU[s] for s in info["scenario"]]
    fig, ax = plt.subplots(figsize=(8.5, 7))
    drawn = dendrogram(
        tree,
        orientation="left",
        labels=names,
        ax=ax,
        color_threshold=0,
        above_threshold_color="#8a949c",
        leaf_font_size=10,
    )
    for label, leaf in zip(ax.get_yticklabels(), drawn["leaves"]):
        # Цвет подписи: тёмно-оранжевый — пожар, синий — помеха.
        label.set_color("#c2410c" if info["y"].iloc[leaf] == c.FIRE else "#1b64be")
    ax.set_xlabel("Расстояние объединения (Уорд). Оранжевый – пожар, синий – помеха")
    ax.grid(False)
    style.save(fig, "cluster_dendrogram")
    info["cluster"] = fcluster(tree, 4, criterion="maxclust")
    return info


def run() -> None:
    """Снижение размерности и кластеризация тактов, относящихся к опытам."""
    table = dataset.load_ticks()
    events = table[table["y"] > 0]
    z, pca = reduce(events)
    loadings = pd.DataFrame(pca.components_, columns=list(c.CHANNELS)).T
    loadings.loc["variance"] = pca.explained_variance_ratio_
    loadings.to_csv(c.RESULTS / "pca_loadings.csv")
    scan = scan_k(z, events)
    scan.to_csv(c.RESULTS / "cluster_kmeans.csv", index=False)
    density = scan_dbscan(z, events)
    density.to_csv(c.RESULTS / "cluster_dbscan.csv", index=False)

    k = int(scan.loc[scan["silhouette"].idxmax(), "k"])
    labels = KMeans(k, n_init=10, random_state=c.SEED).fit_predict(z)
    content = pd.crosstab(labels + 1, events["scenario"])
    content.to_csv(c.RESULTS / "cluster_content.csv")
    plot_choice(scan, k)
    plot_pca(z, events, labels, pca)
    plot_dendrogram(events).to_csv(c.RESULTS / "cluster_experiments.csv")
    print(scan.round(3).to_string(index=False), density.round(3).to_string(index=False), sep="\n")
    print("k =", k, "\n", content.T.to_string())
