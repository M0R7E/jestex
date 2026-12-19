# -*- coding: utf-8 -*-
"""06. Снижение размерности и отбор признаков.

Зачем:
  - визуализировать многомерные данные (2D/3D);
  - ускорить обучение и уменьшить переобучение;
  - убрать мультиколлинеарность и шум;
  - сжать разреженные текстовые признаки (LSA).

Что демонстрируется:
  1. PCA на изображениях цифр 8x8: объяснённая дисперсия, выбор числа компонент,
     ошибка реконструкции, визуализация в 2D, влияние на скорость/качество LogReg.
  2. TruncatedSVD на разреженной TF-IDF матрице текстов (Latent Semantic Analysis).
  3. Отбор признаков на churn: SelectKBest (f_classif) и SelectFromModel (RandomForest).
  4. Когда применять PCA / SVD / отбор признаков и типичные ошибки.

Запуск: python 06_dimensionality_reduction.py
"""

from __future__ import annotations

from importlib import import_module

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import RANDOM_STATE, ensure_dirs, load_csv, savefig, section

prep = import_module("02_preprocessing")


def main() -> None:
    ensure_dirs()

    # =====================================================================
    # 1. PCA НА ИЗОБРАЖЕНИЯХ ЦИФР (64 ПРИЗНАКА)
    # =====================================================================
    section("1. PCA на digits: сколько компонент оставить")
    digits = load_csv("digits.csv")
    y_digits = digits["target"].astype(int).to_numpy()
    X_digits = digits.drop(columns=["target"]).to_numpy()
    print(f"Матрица признаков: {X_digits.shape} (1797 изображений 8x8 = 64 пикселя)")
    print("PCA центрирует данные и ищет ортогональные направления максимальной дисперсии.")
    print("Масштабирование пикселей не нужно (одна шкала 0..16), но в общем случае")
    print("перед PCA ставят StandardScaler, если признаки в разных единицах.")

    pca_full = PCA(random_state=RANDOM_STATE).fit(X_digits)
    cumulative = np.cumsum(pca_full.explained_variance_ratio_)
    for threshold in [0.80, 0.90, 0.95, 0.99]:
        n_comp = int(np.searchsorted(cumulative, threshold) + 1)
        print(f"  Для {threshold * 100:.0f}% дисперсии нужно компонент: {n_comp}")
    print(f"Всего компонент: {len(cumulative)}; первые 2 объясняют {cumulative[1] * 100:.1f}%.")

    # Ошибка реконструкции: сколько информации теряем при сжатии
    print("\nОшибка реконструкции (MSE на train) при разном числе компонент:")
    reconstruction = []
    for n in [2, 5, 10, 20, 30, 40]:
        pca_n = PCA(n_components=n, random_state=RANDOM_STATE)
        X_proj = pca_n.fit_transform(X_digits)
        X_rec = pca_n.inverse_transform(X_proj)
        mse = np.mean((X_digits - X_rec) ** 2)
        reconstruction.append({"n_components": n, "MSE": mse})
        print(f"  n={n:2d}: MSE={mse:.2f}, сохранено дисперсии={pca_n.explained_variance_ratio_.sum() * 100:.1f}%")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(range(1, len(cumulative) + 1), cumulative, color="#4c78a8")
    axes[0].axhline(0.95, linestyle="--", color="#e45756", label="95% дисперсии")
    axes[0].set_xlabel("Число компонент")
    axes[0].set_ylabel("Накопленная доля дисперсии")
    axes[0].set_title("PCA: explained variance ratio")
    axes[0].legend()

    recon_df = pd.DataFrame(reconstruction)
    axes[1].plot(recon_df["n_components"], recon_df["MSE"], marker="o", color="#f58518")
    axes[1].set_xlabel("Число компонент")
    axes[1].set_ylabel("MSE реконструкции")
    axes[1].set_title("Сколько деталей теряем при сжатии")
    savefig(fig, "pca_digits_explained_variance.png")

    # 2D-визуализация
    pca_2d = PCA(n_components=2, random_state=RANDOM_STATE)
    X_2d = pca_2d.fit_transform(X_digits)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=y_digits, cmap="tab10", s=10, alpha=0.7)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Digits в первых двух главных компонентах")
    fig.colorbar(scatter, ax=ax, label="Цифра")
    savefig(fig, "pca_digits_2d.png")
    print("\nНа 2D-графике видно, что даже 2 компоненты частично разделяют цифры,")
    print("но для классификации 2 компонент мало - используем 20-30 или все 64.")

    # =====================================================================
    # 2. ВЛИЯНИЕ PCA НА СКОРОСТЬ И КАЧЕСТВО КЛАССИФИКАЦИИ
    # =====================================================================
    section("2. PCA + LogisticRegression vs без PCA (5-fold CV)")
    Xd_train, Xd_test, yd_train, yd_test = train_test_split(
        X_digits, y_digits, test_size=0.25, random_state=RANDOM_STATE, stratify=y_digits
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    pca_variants = {
        "64 признака (без PCA)": None,
        "PCA 30": 30,
        "PCA 20": 20,
        "PCA 10": 10,
        "PCA 2": 2,
    }
    rows = []
    for name, n_comp in pca_variants.items():
        steps = []
        if n_comp is not None:
            steps.append(("pca", PCA(n_components=n_comp, random_state=RANDOM_STATE)))
        steps.append(("model", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)))
        pipe = Pipeline(steps)
        res = cross_validate(pipe, Xd_train, yd_train, cv=cv, scoring="accuracy", return_train_score=True)
        rows.append(
            {
                "вариант": name,
                "features": n_comp if n_comp else 64,
                "accuracy_cv": res["test_score"].mean(),
                "fit_time": res["fit_time"].mean(),
            }
        )
    pca_results = pd.DataFrame(rows)
    print(pca_results.round(3).to_string(index=False))
    print("\nPCA в Pipeline обучается внутри каждого фолда - утечки из test нет.")
    print("Вывод: 20-30 компонент обычно сохраняют почти всё качество и ускоряют модель;")
    print("2 компоненты хороши для графика, но теряют слишком много информации.")

    best_n = 20
    final_pipe = Pipeline(
        [
            ("pca", PCA(n_components=best_n, random_state=RANDOM_STATE)),
            ("model", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)),
        ]
    ).fit(Xd_train, yd_train)
    print(f"Test accuracy с PCA({best_n}): {accuracy_score(yd_test, final_pipe.predict(Xd_test)):.3f}")

    # =====================================================================
    # 3. TRUNCATED SVD ДЛЯ РАЗРЕЖЕННЫХ ТЕКСТОВ (LSA)
    # =====================================================================
    section("3. TruncatedSVD на TF-IDF: латентно-семантический анализ")
    texts = load_csv("texts.csv")
    X_train_text, X_test_text, y_train_text, y_test_text = train_test_split(
        texts["text"], texts["label"], test_size=0.25, random_state=RANDOM_STATE, stratify=texts["label"]
    )
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X_tfidf_train = vectorizer.fit_transform(X_train_text)
    X_tfidf_test = vectorizer.transform(X_test_text)
    print(f"TF-IDF матрица train: {X_tfidf_train.shape}, доля ненулевых элементов "
          f"{(X_tfidf_train.nnz / np.prod(X_tfidf_train.shape)) * 100:.2f}% (остальное - нули).")

    raw_clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)
    raw_clf.fit(X_tfidf_train, y_train_text)
    raw_acc = accuracy_score(y_test_text, raw_clf.predict(X_tfidf_test))

    svd = TruncatedSVD(n_components=30, random_state=RANDOM_STATE)
    X_svd_train = svd.fit_transform(X_tfidf_train)
    X_svd_test = svd.transform(X_tfidf_test)
    svd_clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)
    svd_clf.fit(X_svd_train, y_train_text)
    svd_acc = accuracy_score(y_test_text, svd_clf.predict(X_svd_test))
    print(f"Объяснённая дисперсия 30 компонент SVD: {svd.explained_variance_ratio_.sum() * 100:.1f}%")
    print(f"Test accuracy TF-IDF ({X_tfidf_train.shape[1]} признаков): {raw_acc:.3f}")
    print(f"Test accuracy TF-IDF + SVD(30): {svd_acc:.3f}")
    print("TruncatedSVD работает с разреженными матрицами и НЕ центрирует данные")
    print("(в отличие от PCA). Применяется для LSA/тематического моделирования и сжатия.")
    print("SVD не обязан улучшать качество - он ищет сжатие, а не классы.")

    # =====================================================================
    # 4. ОТБОР ПРИЗНАКОВ (FEATURE SELECTION) НА CHURN
    # =====================================================================
    section("4. Отбор признаков на churn")
    X, y = prep.load_churn_clean()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    cv_churn = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    base_pipe = Pipeline(
        [
            ("prep", prep.build_preprocessor()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
        ]
    )
    kbest_pipe = Pipeline(
        [
            ("prep", prep.build_preprocessor()),
            ("select", SelectKBest(score_func=f_classif, k=8)),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
        ]
    )
    from_model_pipe = Pipeline(
        [
            ("prep", prep.build_preprocessor()),
            (
                "select",
                SelectFromModel(
                    RandomForestClassifier(n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1),
                    threshold="median",
                ),
            ),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
        ]
    )
    rows = []
    for name, pipe in [
        ("все признаки", base_pipe),
        ("SelectKBest(k=8)", kbest_pipe),
        ("SelectFromModel(RF)", from_model_pipe),
    ]:
        res = cross_validate(pipe, X_train, y_train, cv=cv_churn, scoring="roc_auc", n_jobs=-1)
        rows.append({"подход": name, "roc_auc_cv": res["test_score"].mean(), "fit_time": res["fit_time"].mean()})
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    # Какие признаки выбрал SelectKBest
    kbest_pipe.fit(X_train, y_train)
    feature_names = kbest_pipe.named_steps["prep"].get_feature_names_out()
    mask = kbest_pipe.named_steps["select"].get_support()
    scores = kbest_pipe.named_steps["select"].scores_
    selected = pd.DataFrame({"признак": feature_names[mask], "F-статистика": scores[mask]}).sort_values(
        "F-статистика", ascending=False
    )
    print("\nПризнаки, выбранные SelectKBest (топ-8 по F-статистике):")
    print(selected.round(2).to_string(index=False))
    print("\nВАЖНО: SelectKBest и SelectFromModel стоят ВНУТРИ Pipeline, чтобы отбор")
    print("признаков обучался только на train-фолде. Иначе получим утечку и оптимизм.")

    # =====================================================================
    # 5. ШПАРГАЛКА
    # =====================================================================
    section("Шпаргалка: снижение размерности и отбор признаков")
    print(
        """
  PCA                - линейное сжатие, максимизирует дисперсию; unsupervised (цель
                       не учитывается!). Обязательно масштабировать признаки.
                       Применять: визуализация, шумоподавление, ускорение, мультиколлинеарность.
  TruncatedSVD       - SVD без центрирования, работает с разреженными матрицами;
                       для текстов (LSA), больших sparse-данных.
  LDA                - supervised линейный метод: максимизирует разделимость классов;
                       хорош для визуализации/сжатия перед классификатором.
  t-SNE / UMAP       - ТОЛЬКО визуализация нелинейной структуры; не использовать
                       как признаки для модели (нестабильны, не сохраняют расстояния).
  SelectKBest        - быстрый фильтр по статистике (f_classif, mutual_info, chi2);
                       не учитывает взаимодействия признаков.
  SelectFromModel    - отбор по важности обученной модели (L1, RF, бустинг).
  RFE / RFECV        - рекурсивное исключение признаков; точнее, но дороже.

ТИПИЧНЫЕ ОШИБКИ:
  - делать PCA/отбор на всём датасете до split (утечка);
  - интерпретировать компоненты PCA как исходные признаки;
  - оставлять 2 компоненты для модели только потому, что удобно рисовать;
  - применять PCA к разреженной TF-IDF без TruncatedSVD;
  - думать, что больше признаков всегда лучше.
        """
    )


if __name__ == "__main__":
    main()
