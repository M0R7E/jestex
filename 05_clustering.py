# -*- coding: utf-8 -*-
"""05. Кластеризация: обучение без учителя.

Кластеризация ищет группы похожих объектов, когда целевой переменной нет:
сегментация клиентов, группировка товаров, сжатие/поиск структуры данных.

Что демонстрируется:
  1. Стандартизация признаков (обязательна для методов на расстояниях!).
  2. KMeans: выбор k по инерции (elbow) и silhouette, финальная модель.
  3. AgglomerativeClustering (иерархический, Ward), GaussianMixture, DBSCAN.
  4. Внутренние метрики: silhouette, Calinski-Harabasz, Davies-Bouldin.
  5. Профили кластеров (что это за группы людей) и визуализация через PCA.
  6. Когда какой алгоритм кластеризации использовать.

Запуск: python 05_clustering.py
"""

from __future__ import annotations

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from common import ARTIFACTS_DIR, RANDOM_STATE, ensure_dirs, load_csv, savefig, section

FEATURES = ["annual_income", "spending_score", "age", "purchases_per_year"]


def cluster_metrics(X_scaled: np.ndarray, labels: np.ndarray) -> dict[str, float] | None:
    """Внутренние метрики качества кластеризации (метки не нужны).

    silhouette: от -1 до 1, выше = объекты плотнее в своих кластерах и дальше от чужих.
    calinski_harabasz: отношение межкластерной дисперсии к внутрикластерной, выше лучше.
    davies_bouldin: среднее отношение внутрикластерного разброса к расстоянию между
                    кластерами, ниже лучше (минимум 0).
    Шум DBSCAN (метка -1) исключаем из расчёта.
    """
    mask = labels != -1
    unique = np.unique(labels[mask])
    if len(unique) < 2 or mask.sum() <= len(unique):
        return None
    Xm, lm = X_scaled[mask], labels[mask]
    return {
        "silhouette": silhouette_score(Xm, lm),
        "calinski_harabasz": calinski_harabasz_score(Xm, lm),
        "davies_bouldin": davies_bouldin_score(Xm, lm),
        "n_clusters": int(len(unique)),
        "noise_share_%": float((labels == -1).mean() * 100),
    }


def main() -> None:
    ensure_dirs()
    df = load_csv("customers.csv")
    X = df[FEATURES].copy()

    # =====================================================================
    # 1. МАСШТАБИРОВАНИЕ
    # =====================================================================
    section("1. Подготовка: масштабирование признаков")
    print(df.head().to_string(index=False))
    print("\nПризнаки имеют разный масштаб: доход ~ десятки тысяч, score ~ 0-100.")
    print("KMeans/DBSCAN/иерархическая кластеризация используют евклидово расстояние,")
    print("поэтому без StandardScaler доход доминировал бы и портил результат.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print(f"После StandardScaler: mean={X_scaled.mean(axis=0).round(2)}, "
          f"std={X_scaled.std(axis=0).round(2)}")

    # =====================================================================
    # 2. KMEANS: ВЫБОР ЧИСЛА КЛАСТЕРОВ
    # =====================================================================
    section("2. KMeans: выбор k (elbow + silhouette)")
    k_values = range(2, 9)
    k_rows = []
    inertias = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        k_rows.append(
            {
                "k": k,
                "inertia": km.inertia_,
                "silhouette": silhouette_score(X_scaled, labels),
                "calinski_harabasz": calinski_harabasz_score(X_scaled, labels),
                "davies_bouldin": davies_bouldin_score(X_scaled, labels),
            }
        )
    k_table = pd.DataFrame(k_rows)
    print(k_table.round(3).to_string(index=False))
    best_k_sil = int(k_table.loc[k_table["silhouette"].idxmax(), "k"])
    print(f"\nЛучший k по silhouette: {best_k_sil}")
    print("Inertia (сумма квадратов расстояний до центров) всегда падает с ростом k,")
    print("поэтому 'локоть' ищем глазами, а silhouette/CH/DB помогают формально.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(list(k_values), inertias, marker="o", color="#4c78a8")
    axes[0].set_xlabel("Число кластеров k")
    axes[0].set_ylabel("Inertia")
    axes[0].set_title("Метод локтя (elbow)")
    axes[1].plot(list(k_values), k_table["silhouette"], marker="o", color="#e45756")
    axes[1].set_xlabel("Число кластеров k")
    axes[1].set_ylabel("Silhouette")
    axes[1].set_title("Silhouette score (выше = лучше)")
    savefig(fig, "clustering_k_selection.png")

    # Финальный KMeans: берем k=4 (в данных 4 бизнес-сегмента; silhouette тоже
    # обычно максимален около 4). В реальности k выбирают по метрикам + бизнесу.
    K = 4
    print(f"\nДля финальной модели берём k={K} (совпадает с бизнес-логикой 4 сегментов).")
    kmeans = KMeans(n_clusters=K, n_init=20, random_state=RANDOM_STATE)
    km_labels = kmeans.fit_predict(X_scaled)
    print("Размеры кластеров KMeans:", dict(zip(*np.unique(km_labels, return_counts=True))))

    # =====================================================================
    # 3. ПРОФИЛИ КЛАСТЕРОВ
    # =====================================================================
    section("3. Профили кластеров KMeans (интерпретация!)")
    df_profile = df.copy()
    df_profile["cluster"] = km_labels
    profile = df_profile.groupby("cluster")[FEATURES].mean().round(1)
    profile["размер"] = df_profile.groupby("cluster").size()
    print(profile.to_string())
    print("\nКак читать: кластер с высоким доходом и высоким spending_score - премиум;")
    print("высокий доход + низкий score - рациональные/экономные;")
    print("низкий доход + высокий score - импульсивные молодые;")
    print("низкий доход + низкий score - экономные старшие. Названия даём по смыслу.")

    names = {}
    for cluster_id, row in profile.iterrows():
        if row["annual_income"] > profile["annual_income"].median():
            names[cluster_id] = "Премиум" if row["spending_score"] > profile["spending_score"].median() else "Рациональные"
        else:
            names[cluster_id] = "Импульсивные" if row["spending_score"] > profile["spending_score"].median() else "Экономные"
    df_profile["segment"] = df_profile["cluster"].map(names)
    print("\nСегменты:", df_profile["segment"].value_counts().to_dict())

    # =====================================================================
    # 4. ДРУГИЕ АЛГОРИТМЫ КЛАСТЕРИЗАЦИИ
    # =====================================================================
    section("4. Сравнение KMeans, Agglomerative, GaussianMixture, DBSCAN")
    agg = AgglomerativeClustering(n_clusters=K, linkage="ward")
    agg_labels = agg.fit_predict(X_scaled)

    gmm = GaussianMixture(n_components=K, covariance_type="full", random_state=RANDOM_STATE, n_init=5)
    gmm_labels = gmm.fit_predict(X_scaled)
    gmm_proba = gmm.predict_proba(X_scaled)
    print(f"GMM: средняя максимальная вероятность принадлежности кластеру = "
          f"{gmm_proba.max(axis=1).mean():.3f} (soft clustering)")

    # DBSCAN: eps подбираем по графику k-расстояний (k = min_samples)
    min_samples = 8
    neighbors = NearestNeighbors(n_neighbors=min_samples).fit(X_scaled)
    distances, _ = neighbors.kneighbors(X_scaled)
    k_distances = np.sort(distances[:, -1])
    # eps=0.4 найден перебором по k-расстояниям; на этих данных он даёт 4 кластера,
    # но помечает часть пограничных точек шумом (честно показываем цену DBSCAN).
    eps = 0.4
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    db_labels = dbscan.fit_predict(X_scaled)
    print(f"DBSCAN(eps={eps}, min_samples={min_samples}): "
          f"кластеров={len(set(db_labels) - {-1})}, шум={np.mean(db_labels == -1) * 100:.1f}%")
    print("DBSCAN сам определяет число кластеров и помечает выбросы шумом (-1),")
    print("но чувствителен к eps и плохо работает при разной плотности кластеров.")

    # Сводная таблица метрик
    rows = []
    for name, labels in [
        ("KMeans (k=4)", km_labels),
        ("Agglomerative Ward (k=4)", agg_labels),
        ("GaussianMixture (k=4)", gmm_labels),
        ("DBSCAN", db_labels),
    ]:
        m = cluster_metrics(X_scaled, labels)
        if m:
            m["model"] = name
            rows.append(m)
        else:
            print(f"{name}: недостаточно кластеров/объектов для метрик")
    comparison = pd.DataFrame(rows).set_index("model")[
        ["n_clusters", "silhouette", "calinski_harabasz", "davies_bouldin", "noise_share_%"]
    ]
    print("\nСравнение (silhouette/CH выше лучше, DB ниже лучше):")
    print(comparison.round(3).to_string())

    # Согласованность разбиений (без истинных меток)
    print("\nСогласованность с KMeans (ARI, NMI; 1 = одинаковые разбиения):")
    for name, labels in [("Agglomerative", agg_labels), ("GMM", gmm_labels)]:
        print(f"  {name:14s}: ARI={adjusted_rand_score(km_labels, labels):.3f}, "
              f"NMI={normalized_mutual_info_score(km_labels, labels):.3f}")

    # GMM: выбор числа компонент по BIC/AIC
    print("\nGaussianMixture: выбор числа компонент по BIC (меньше = лучше):")
    gmm_selection = []
    for n in range(2, 8):
        gm = GaussianMixture(n_components=n, covariance_type="full", random_state=RANDOM_STATE, n_init=3)
        gm.fit(X_scaled)
        gmm_selection.append({"n_components": n, "BIC": gm.bic(X_scaled), "AIC": gm.aic(X_scaled)})
    print(pd.DataFrame(gmm_selection).round(1).to_string(index=False))

    # =====================================================================
    # 5. ВИЗУАЛИЗАЦИЯ ЧЕРЕЗ PCA
    # =====================================================================
    section("5. Визуализация кластеров в 2D через PCA")
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    print(f"Доля объяснённой дисперсии первыми двумя компонентами: "
          f"{pca.explained_variance_ratio_.round(3)} (сумма {pca.explained_variance_ratio_.sum():.3f})")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for cid in sorted(np.unique(km_labels)):
        mask = km_labels == cid
        axes[0].scatter(
            df.loc[mask, "annual_income"],
            df.loc[mask, "spending_score"],
            s=18,
            alpha=0.65,
            label=f"{names[cid]} ({cid})",
        )
    axes[0].set_xlabel("Годовой доход, тыс. руб.")
    axes[0].set_ylabel("Spending score")
    axes[0].set_title("KMeans: доход vs spending_score")
    axes[0].legend(fontsize=8)

    scatter = axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=km_labels, cmap="tab10", s=18, alpha=0.7)
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].set_title("KMeans в пространстве первых двух PC")
    fig.colorbar(scatter, ax=axes[1], label="Кластер")
    savefig(fig, "clustering_clusters.png")

    # Сохраняем scaler + KMeans как единый артефакт (в реальном проекте - Pipeline)
    artifact = {"scaler": scaler, "kmeans": kmeans, "features": FEATURES, "segment_names": names}
    path = ARTIFACTS_DIR / "clustering_kmeans.joblib"
    joblib.dump(artifact, path)
    print(f"\nМодель сохранена: {path}")

    # =====================================================================
    # 6. ШПАРГАЛКА
    # =====================================================================
    section("Шпаргалка: какой алгоритм кластеризации выбрать")
    print(
        """
  KMeans          - быстрый, простой, кластеры сферические и примерно равного
                    размера; нужно задать k; чувствителен к масштабу и выбросам.
  Agglomerative    - иерархия (дендрограмма), можно выбрать k после обучения;
  (Ward/complete)   малые/средние данные, не требует задавать k при linkage-режиме;
                    O(n^2) по памяти, хуже на очень больших данных.
  GaussianMixture  - мягкая кластеризация (вероятности), эллиптические кластеры
                    разного размера и ориентации; выбор k по BIC/AIC.
  DBSCAN           - кластеры произвольной формы + выбросы (шум); не нужно k;
                    чувствителен к eps/min_samples, плохо при разной плотности.
  HDBSCAN          - современная альтернатива DBSCAN для разной плотности
                    (библиотека hdbscan / sklearn-совместимые реализации).

Метрики без разметки:
  silhouette (-1..1, выше лучше), Calinski-Harabasz (выше), Davies-Bouldin (ниже),
  inertia (только для KMeans, ищем локоть), BIC/AIC (для GMM).
С разметкой (если есть эталон): ARI, NMI, homogeneity/completeness/v-measure.

ТИПИЧНЫЕ ОШИБКИ:
  - не масштабировать признаки;
  - выбирать k только по inertia (она всегда уменьшается);
  - интерпретировать кластеры без профилей и проверки на здравый смысл;
  - ожидать, что кластеры = реальные классы (это гипотезы, а не истина);
  - оценивать DBSCAN silhouette по шуму как обычному кластеру.
        """
    )


if __name__ == "__main__":
    main()
