# -*- coding: utf-8 -*-
"""10. Рекомендательные системы.

Задача: для каждого пользователя отранжировать товары и предложить top-K тех,
что ему понравятся. Это задача ранжирования, а не обычной классификации:
важен ПОРЯДОК рекомендаций и качество первых K позиций.

Что демонстрируется:
  1. Popularity baseline (взвешенный рейтинг) - обязательная точка отсчёта.
  2. Content-based: профиль пользователя по признакам товаров (категория, цена, качество).
  3. Item-based collaborative filtering: похожесть товаров по совместным оценкам.
  4. Matrix factorization через TruncatedSVD (латентные факторы).
  5. Честный leave-out split по взаимодействиям и метрики Precision@10,
     Recall@10, NDCG@10 по релевантным (рейтинг >= 4) отложенным товарам.
  6. Холодный старт, когда какой подход использовать, типичные ошибки.

Запуск: python 10_recommender.py
"""

from __future__ import annotations

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import ARTIFACTS_DIR, RANDOM_STATE, ensure_dirs, load_csv, savefig, section

K = 10
RELEVANCE_THRESHOLD = 4


def build_rating_matrix(df: pd.DataFrame, user_ids, item_ids) -> np.ndarray:
    """Строит матрицу user x item; 0 = взаимодействия не было (не оценка 0!)."""
    u2i = {u: i for i, u in enumerate(user_ids)}
    i2i = {it: i for i, it in enumerate(item_ids)}
    R = np.zeros((len(user_ids), len(item_ids)), dtype=float)
    for row in df.itertuples(index=False):
        R[u2i[row.user_id], i2i[row.item_id]] = row.rating
    return R


def evaluate_scores(
    scores: np.ndarray,
    train: pd.DataFrame,
    test: pd.DataFrame,
    user_ids,
    item_ids,
    k: int = K,
    threshold: int = RELEVANCE_THRESHOLD,
) -> dict:
    """Считает ranking-метрики top-K по отложенным релевантным товарам.

    Relevance = отложенный товар с оценкой >= threshold (пользователю понравился).
    Precision@K = доля релевантных среди K рекомендаций.
    Recall@K    = какая доля отложенных релевантных товаров попала в top-K.
    NDCG@K      = качество ранжирования с дисконтом 1/log2(rank+1).
    Пользователи без релевантных отложенных товаров исключаются из среднего.
    """
    u2i = {u: i for i, u in enumerate(user_ids)}
    it2i = {it: i for i, it in enumerate(item_ids)}
    seen = {
        u: set(g["item_id"].map(it2i))
        for u, g in train.groupby("user_id")
    }
    relevant = {
        u: set(g.loc[g["rating"] >= threshold, "item_id"].map(it2i))
        for u, g in test.groupby("user_id")
    }
    metrics = {"precision": [], "recall": [], "ndcg": []}
    all_items = np.arange(len(item_ids))

    for user, rel in relevant.items():
        if not rel or user not in u2i:
            continue
        ui = u2i[user]
        candidates = np.array([j for j in all_items if j not in seen.get(user, set())])
        if len(candidates) == 0:
            continue
        user_scores = scores[ui, candidates]
        order = np.argsort(-user_scores, kind="stable")[:k]
        top_items = candidates[order]
        hits = [rank for rank, item in enumerate(top_items) if item in rel]
        precision = len(hits) / k
        recall = len(hits) / len(rel)
        dcg = sum(1.0 / np.log2(rank + 2) for rank in hits)
        idcg = sum(1.0 / np.log2(rank + 2) for rank in range(min(k, len(rel))))
        metrics["precision"].append(precision)
        metrics["recall"].append(recall)
        metrics["ndcg"].append(dcg / idcg if idcg > 0 else 0.0)

    n_users = len(metrics["precision"])
    return {
        "Precision@10": float(np.mean(metrics["precision"])) if n_users else 0.0,
        "Recall@10": float(np.mean(metrics["recall"])) if n_users else 0.0,
        "NDCG@10": float(np.mean(metrics["ndcg"])) if n_users else 0.0,
        "n_users": n_users,
    }


def mask_seen(scores: np.ndarray, train: pd.DataFrame, user_ids, item_ids) -> np.ndarray:
    """Уже просмотренные/оценённые товары нельзя рекомендовать повторно."""
    u2i = {u: i for i, u in enumerate(user_ids)}
    it2i = {it: i for i, it in enumerate(item_ids)}
    masked = scores.copy().astype(float)
    for row in train.itertuples(index=False):
        masked[u2i[row.user_id], it2i[row.item_id]] = -np.inf
    return masked


def main() -> None:
    ensure_dirs()
    rng = np.random.default_rng(RANDOM_STATE)
    items = load_csv("items.csv")
    interactions = load_csv("interactions.csv")
    print(f"Товаров: {len(items)}, пользователей: {interactions['user_id'].nunique()}, "
          f"оценок: {len(interactions)}")
    print(f"Средняя оценка: {interactions['rating'].mean():.2f}; "
          f"матрица user-item заполнена на "
          f"{len(interactions) / (interactions['user_id'].nunique() * len(items)) * 100:.1f}%")

    # =====================================================================
    # 1. TRAIN/TEST SPLIT ПО ВЗАИМОДЕЙСТВИЯМ
    # =====================================================================
    section("1. Отложенная часть взаимодействий (по 20% на пользователя)")
    test_mask = np.zeros(len(interactions), dtype=bool)
    for _, idx in interactions.groupby("user_id").groups.items():
        idx = np.asarray(list(idx))
        n_test = max(1, int(round(0.2 * len(idx))))
        test_idx = rng.choice(idx, size=n_test, replace=False)
        test_mask[test_idx] = True
    train = interactions[~test_mask].reset_index(drop=True)
    test = interactions[test_mask].reset_index(drop=True)
    print(f"train={len(train)}, test={len(test)}")
    print("Тестовые оценки НЕ попадают в матрицу обучения - иначе это утечка.")
    print("В реальной системе split делают по времени: последние взаимодействия в test.")

    user_ids = sorted(interactions["user_id"].unique())
    item_ids = sorted(items["item_id"].unique())
    R_train = build_rating_matrix(train, user_ids, item_ids)
    print(f"Матрица train: {R_train.shape}, ненулевых: {(R_train > 0).sum()}")

    # =====================================================================
    # 2. МОДЕЛИ РЕКОМЕНДАЦИЙ
    # =====================================================================
    section("2. Обучение рекомендательных моделей")

    # --- 2.1 Popularity baseline (байесовское сглаживание среднего) ---
    counts = (R_train > 0).sum(axis=0)
    sums = R_train.sum(axis=0)
    global_mean = R_train[R_train > 0].mean()
    m = 5.0  # вес априорного среднего
    pop_scores = (sums + m * global_mean) / (counts + m)
    scores_pop = np.tile(pop_scores, (len(user_ids), 1))
    print("Popularity: рейтинг товара со сглаживанием: (sum + m*mean)/(count + m).")
    print("  Топ-5 популярных товаров:", [item_ids[j] for j in np.argsort(-pop_scores)[:5]])
    print("  Плюс: работает для новых пользователей. Минус: одинаковые рекомендации всем,")
    print("  популярность съедает разнообразие и новые товары.")

    # --- 2.2 Content-based ---
    # Признаки товара: категория (one-hot) + log(цена) + качество (масштабированы)
    cat_ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    cat_features = cat_ohe.fit_transform(items[["category"]])
    num_features = StandardScaler().fit_transform(
        np.column_stack([np.log1p(items["price"].to_numpy()), items["quality"].to_numpy()])
    )
    item_features = np.hstack([cat_features, num_features])

    # Профиль пользователя = взвешенное среднее признаков понравившихся товаров.
    # Чем выше оценка, тем больше вес; товары с оценкой <=2 почти не влияют.
    pref_weights = np.where(R_train > 0, np.maximum(R_train - 2.5, 0.1), 0.0)
    weight_sum = pref_weights.sum(axis=1, keepdims=True)
    user_profiles = (pref_weights @ item_features) / np.where(weight_sum > 0, weight_sum, 1.0)
    scores_content = cosine_similarity(user_profiles, item_features)
    print("\nContent-based: профиль пользователя = среднее признаков понравившихся товаров;")
    print("  косинусная близость профиля к товару. Плюс: работает для новых товаров")
    print("  (cold start item), не нужны оценки других пользователей. Минус: не находит")
    print("  неожиданные межкатегорийные связи, зависит от качества метаданных.")

    # --- 2.3 Item-based collaborative filtering ---
    binary = (R_train > 0).astype(float)
    item_sim = cosine_similarity(R_train.T)  # похожесть товаров по векторам оценок
    np.fill_diagonal(item_sim, 0.0)
    numerator = R_train @ item_sim
    denominator = binary @ np.abs(item_sim)
    scores_itemcf = numerator / np.maximum(denominator, 1e-9)
    print("\nItem-based CF: оценка(u, i) = средневзвешенная оценка похожих товаров.")
    print("  item-item cosine по столбцам матрицы оценок. Плюс: интерпретируемо, стабильно;")
    print("  минус: разреженность и холодный старт новых товаров/пользователей.")

    # --- 2.4 Matrix factorization (TruncatedSVD) ---
    svd = TruncatedSVD(n_components=12, random_state=RANDOM_STATE)
    user_factors = svd.fit_transform(R_train)
    scores_svd = svd.inverse_transform(user_factors)
    print("\nMatrix factorization (TruncatedSVD, 12 факторов): R ~ U * S * V^T.")
    print("  Плюс: латентные предпочтения, сжатие разреженной матрицы, масштабируется.")
    print("  Минус: сложнее интерпретировать, нужна настройка числа факторов/регуляризации.")
    print(f"  Объяснённая дисперсия SVD: {svd.explained_variance_ratio_.sum() * 100:.1f}%")

    # =====================================================================
    # 3. ОЦЕНКА TOP-K
    # =====================================================================
    section("3. Оценка качества top-10 на отложенных взаимодействиях")
    score_matrices = {
        "Popularity": scores_pop,
        "Content-based": scores_content,
        "Item-based CF": scores_itemcf,
        "SVD (matrix factorization)": scores_svd,
    }
    rows = []
    for name, scores in score_matrices.items():
        masked = mask_seen(scores, train, user_ids, item_ids)
        m = evaluate_scores(masked, train, test, user_ids, item_ids)
        m["model"] = name
        rows.append(m)
    results = pd.DataFrame(rows).set_index("model")[
        ["Precision@10", "Recall@10", "NDCG@10", "n_users"]
    ].sort_values("NDCG@10", ascending=False)
    print(results.round(3).to_string())
    print("\nPrecision@10: сколько из 10 рекомендаций понравились бы пользователю.")
    print("Recall@10: какую долю отложенных понравившихся товаров мы нашли.")
    print("NDCG@10: учитывает позицию - релевантные выше ценнее. Выбираем по NDCG@10.")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    plot_df = results.sort_values("NDCG@10")
    x = np.arange(len(plot_df))
    width = 0.26
    ax.barh(x - width, plot_df["Precision@10"], height=width, label="Precision@10", color="#4c78a8")
    ax.barh(x, plot_df["Recall@10"], height=width, label="Recall@10", color="#f58518")
    ax.barh(x + width, plot_df["NDCG@10"], height=width, label="NDCG@10", color="#54a24b")
    ax.set_yticks(x, plot_df.index)
    ax.set_xlabel("Значение метрики")
    ax.set_title("Сравнение рекомендательных моделей (K=10)")
    ax.legend()
    savefig(fig, "recommender_metrics.png")

    best_name = results.index[0]
    best_scores = mask_seen(score_matrices[best_name], train, user_ids, item_ids)
    print(f"\nЛучшая модель по NDCG@10: {best_name}")

    # =====================================================================
    # 4. ПРИМЕР РЕКОМЕНДАЦИЙ ПОЛЬЗОВАТЕЛЮ
    # =====================================================================
    section("4. Пример: что рекомендуем одному пользователю")
    sample_user = user_ids[0]
    ui = user_ids.index(sample_user)
    sample_train = train[train["user_id"] == sample_user]
    liked = sample_train[sample_train["rating"] >= 4].merge(items, on="item_id")
    print(f"Пользователь {sample_user}. Понравившиеся товары в train:")
    if len(liked):
        print(liked[["item_id", "category", "price", "quality", "rating"]].to_string(index=False))
    else:
        print("  (нет оценок >= 4)")

    item_index = {it: i for i, it in enumerate(item_ids)}
    scores_u = best_scores[ui].copy()
    top_idx = np.argsort(-scores_u)[:K]
    top_idx = [j for j in top_idx if np.isfinite(scores_u[j])]
    recs = items.iloc[top_idx][["item_id", "category", "price", "quality"]].copy()
    recs.insert(0, "rank", range(1, len(recs) + 1))
    print(f"\nTop-{K} рекомендаций ({best_name}):")
    print(recs.to_string(index=False))
    print("\nВ продакшене к этому добавляют бизнес-правила: наличие на складе, маржа,")
    print("разнообразие (не 10 товаров одной категории), свежесть и цензуру контента.")

    # Сохраняем симметричную матрицу похожести товаров для примера
    artifact = {
        "item_ids": item_ids,
        "item_similarity": item_sim,
        "best_model": best_name,
    }
    path = ARTIFACTS_DIR / "recommender_item_similarity.joblib"
    joblib.dump(artifact, path)
    print(f"Артефакт сохранён: {path}")

    # =====================================================================
    # 5. ШПАРГАЛКА ПО РЕКОМЕНДАЦИЯМ
    # =====================================================================
    section("Шпаргалка: рекомендательные системы")
    print(
        """
  Popularity            - быстрый baseline и холодный старт для новых пользователей;
                          не персонализирует, усиливает популярность.
  Content-based         - использует признаки товара/пользователя; решает cold start
                          товаров, работает без чужих оценок; нужны хорошие признаки.
  User-based CF         - "похожие пользователи покупали..." ; проще, но плохо
                          масштабируется (n пользователей) и страдает от разреженности.
  Item-based CF         - "с этим товаром часто покупают..." ; стабильнее и
                          масштабируется лучше user-based, хорошо для e-commerce.
  Matrix factorization  - SVD/ALS/NMF/SVD++; латентные факторы, хорош для больших
                          разреженных матриц; cold start решается гибридом.
  Гибридные/нейросетевые - LightFM, двухбашенные модели, SASRec/BERT4Rec (последовательности),
                          ранжирование (learning-to-rank); сложнее и требуют данных.

МЕТРИКИ:
  Ranking: Precision@K, Recall@K, MAP@K, NDCG@K, HitRate@K.
  Покрытие каталога (coverage), разнообразие (intra-list diversity), новизна,
  устойчивость к популярности; бизнес-метрики: CTR, конверсия, выручка, retention.
  Offline-метрики не гарантируют онлайн-эффект -> A/B-тест.

ХОЛОДНЫЙ СТАРТ:
  новый пользователь -> популярное/контекст/онбординг-опрос/контентные признаки;
  новый товар        -> content-based по метаданным;
  мало данных        -> гибрид popularity + content + CF.

ТИПИЧНЫЕ ОШИБКИ:
  - включить тестовые взаимодействия в матрицу обучения (утечка);
  - рекомендовать уже купленное/просмотренное;
  - оценивать по MSE восстановления рейтингов вместо качества top-K;
  - случайный split, когда важна временная динамика (берите последние по времени);
  - отсутствие popularity-baseline и сравнение только "с собой";
  - оптимизировать только точность в ущерб разнообразию и покрытию каталога.
        """
    )


if __name__ == "__main__":
    main()
