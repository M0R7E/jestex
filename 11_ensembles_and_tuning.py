# -*- coding: utf-8 -*-
"""11. Ансамбли и подбор гиперпараметров.

Ансамбли объединяют несколько моделей, чтобы снизить дисперсию/смещение:
  - Bagging: много моделей на бутстрап-выборках -> снижает variance (например, RandomForest).
  - Boosting: последовательное исправление ошибок -> снижает bias (GradientBoosting).
  - Voting: голосование нескольких разных моделей (hard - классы, soft - вероятности).
  - Stacking: мета-модель учится комбинировать предсказания базовых моделей
    на out-of-fold предсказаниях (важно: внутри Stacking используется CV).

Подбор гиперпараметров:
  - GridSearchCV перебирает все комбинации сетки;
  - RandomizedSearchCV случайно сэмплирует из распределений (быстрее при большом пространстве);
  - Оба должны работать с Pipeline и использовать CV ТОЛЬКО на train.

Запуск: python 11_ensembles_and_tuning.py
"""

from __future__ import annotations

import time
from importlib import import_module

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.ensemble import (
    BaggingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from common import ARTIFACTS_DIR, RANDOM_STATE, ensure_dirs, savefig, section

prep = import_module("02_preprocessing")


def make_pipe(model) -> Pipeline:
    return Pipeline([("prep", prep.build_preprocessor()), ("model", model)])


def main() -> None:
    ensure_dirs()
    X, y = prep.load_churn_clean()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    print(f"Данные: train={X_train.shape[0]}, test={X_test.shape[0]}, доля churn=1={y_train.mean():.3f}")

    # =====================================================================
    # 1. АНСАМБЛИ
    # =====================================================================
    section("1. Сравнение одиночных моделей и ансамблей (5-fold CV ROC-AUC)")
    logreg = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)
    rf = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=3, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
    )
    hgb = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=200,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    ensemble_models = {
        "LogisticRegression (одиночная)": make_pipe(logreg),
        "RandomForest (bagging)": make_pipe(rf),
        "HistGradientBoosting (boosting)": make_pipe(hgb),
        "Bagging(DecisionTree)": make_pipe(
            BaggingClassifier(
                estimator=DecisionTreeClassifier(min_samples_leaf=2, class_weight="balanced", random_state=RANDOM_STATE),
                n_estimators=120,
                max_samples=0.8,
                max_features=0.8,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        ),
        "Voting (soft)": make_pipe(
            VotingClassifier(
                estimators=[
                    ("lr", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
                    (
                        "rf",
                        RandomForestClassifier(
                            n_estimators=200,
                            min_samples_leaf=3,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                    (
                        "hgb",
                        HistGradientBoostingClassifier(
                            learning_rate=0.05,
                            max_iter=200,
                            max_leaf_nodes=15,
                            l2_regularization=1.0,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ],
                voting="soft",
                weights=[1, 1, 1],
            )
        ),
        "Stacking (LR+RF+HGB -> LR)": make_pipe(
            StackingClassifier(
                estimators=[
                    ("lr", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
                    (
                        "rf",
                        RandomForestClassifier(
                            n_estimators=200,
                            min_samples_leaf=3,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                    (
                        "hgb",
                        HistGradientBoostingClassifier(
                            learning_rate=0.05,
                            max_iter=200,
                            max_leaf_nodes=15,
                            l2_regularization=1.0,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ],
                final_estimator=LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
                cv=3,
                stack_method="auto",
                passthrough=False,
            )
        ),
    }

    rows = []
    for name, pipe in ensemble_models.items():
        res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "f1": "f1"},
            n_jobs=-1,
        )
        rows.append(
            {
                "model": name,
                "roc_auc": res["test_roc_auc"].mean(),
                "roc_auc_std": res["test_roc_auc"].std(),
                "f1": res["test_f1"].mean(),
                "fit_time": res["fit_time"].mean(),
            }
        )
    ens_table = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    print(ens_table.round(3).to_string(index=False))
    print("\nВажно: ансамбль не всегда лучше лучшей одиночной модели. Если базовые модели")
    print("ошибаются одинаково, голосование не поможет; ансамбль полезен, когда модели")
    print("разнообразны (линейная + деревья + бустинг) и их ошибки слабо коррелируют.")

    best_ens_name = ens_table.iloc[0]["model"]
    print(f"\nЛучший ансамбль/модель по CV ROC-AUC: {best_ens_name}")
    best_ens = ensemble_models[best_ens_name].fit(X_train, y_train)
    proba = best_ens.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    print(f"Test ROC-AUC={roc_auc_score(y_test, proba):.3f}, "
          f"F1={f1_score(y_test, pred):.3f}")

    plot_df = ens_table.sort_values("roc_auc")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(plot_df["model"], plot_df["roc_auc"], xerr=plot_df["roc_auc_std"], color="#4c78a8", alpha=0.85)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("ROC-AUC (CV, mean +/- std)")
    ax.set_title("Одиночные модели vs ансамбли")
    savefig(fig, "ensembles_comparison.png")

    # =====================================================================
    # 2. GRIDSEARCHCV: ПОЛНЫЙ ПЕРЕБОР
    # =====================================================================
    section("2. GridSearchCV для HistGradientBoosting")
    hgb_pipe = make_pipe(
        HistGradientBoostingClassifier(class_weight="balanced", random_state=RANDOM_STATE)
    )
    param_grid = {
        "model__learning_rate": [0.03, 0.08],
        "model__max_leaf_nodes": [7, 15],
        "model__l2_regularization": [0.0, 1.0],
    }
    # 2*2*2 = 8 комбинаций x 5 фолдов = 40 обучений
    grid = GridSearchCV(
        hgb_pipe,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=True,
    )
    t0 = time.perf_counter()
    grid.fit(X_train, y_train)
    grid_time = time.perf_counter() - t0
    print(f"Перебрано комбинаций: {len(grid.cv_results_['params'])}; время: {grid_time:.1f} с")
    print(f"Лучшие параметры: {grid.best_params_}")
    print(f"Лучший CV ROC-AUC: {grid.best_score_:.4f}")
    grid_test_auc = roc_auc_score(y_test, grid.best_estimator_.predict_proba(X_test)[:, 1])
    print(f"Test ROC-AUC лучшей модели: {grid_test_auc:.4f}")

    grid_df = pd.DataFrame(grid.cv_results_)
    show_cols = [
        "param_model__learning_rate",
        "param_model__max_leaf_nodes",
        "param_model__l2_regularization",
        "mean_train_score",
        "mean_test_score",
        "std_test_score",
    ]
    print("\nТоп-5 комбинаций по CV ROC-AUC:")
    print(grid_df.sort_values("mean_test_score", ascending=False)[show_cols].head(5).round(4).to_string(index=False))
    print("\nСравните mean_train_score и mean_test_score: большой разрыв = переобучение.")
    print("Маленький разрыв при низком test-score = недообучение (underfitting).")

    # =====================================================================
    # 3. RANDOMIZEDSEARCHCV: СЛУЧАЙНЫЙ ПОИСК
    # =====================================================================
    section("3. RandomizedSearchCV (12 случайных комбинаций)")
    param_distributions = {
        "model__learning_rate": loguniform(0.02, 0.15),
        "model__max_leaf_nodes": randint(7, 31),
        "model__l2_regularization": loguniform(1e-3, 10.0),
        "model__max_iter": randint(150, 400),
    }
    randomized = RandomizedSearchCV(
        hgb_pipe,
        param_distributions=param_distributions,
        n_iter=12,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
    )
    t0 = time.perf_counter()
    randomized.fit(X_train, y_train)
    rand_time = time.perf_counter() - t0
    print(f"Время: {rand_time:.1f} с")
    print("Лучшие параметры:")
    for k, v in randomized.best_params_.items():
        print(f"  {k}: {v}")
    print(f"Лучший CV ROC-AUC: {randomized.best_score_:.4f}")
    rand_test_auc = roc_auc_score(y_test, randomized.best_estimator_.predict_proba(X_test)[:, 1])
    print(f"Test ROC-AUC лучшей модели: {rand_test_auc:.4f}")

    print("\nGrid vs Randomized:")
    print("  Grid: гарантированно проверяет сетку, но растёт экспоненциально с числом параметров.")
    print("  Randomized: быстрее на большом пространстве, часто находит почти такое же качество;")
    print("  задаём n_iter и распределения (loguniform для lr/alpha, randint для целых).")

    # =====================================================================
    # 4. ДИАГНОСТИКА ПЕРЕОБУЧЕНИЯ (TRAIN vs VALIDATION)
    # =====================================================================
    section("4. Диагностика: train vs validation на CV")
    default_pipe = make_pipe(
        HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, max_leaf_nodes=15, l2_regularization=1.0,
            class_weight="balanced", random_state=RANDOM_STATE
        )
    )
    diag_rows = []
    for name, pipe in [("HGB по умолчанию", default_pipe), ("HGB после RandomizedSearch", randomized.best_estimator_)]:
        res = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring="roc_auc",
            return_train_score=True, n_jobs=-1
        )
        diag_rows.append(
            {
                "model": name,
                "train_auc": res["train_score"].mean(),
                "val_auc": res["test_score"].mean(),
                "gap": res["train_score"].mean() - res["test_score"].mean(),
            }
        )
    print(pd.DataFrame(diag_rows).round(3).to_string(index=False))
    print("\nЕсли train >> val: модель переобучена -> больше регуляризации, меньше сложности,")
    print("больше данных/признаков. Если train и val оба низкие: недообучение -> сложнее модель,")
    print("лучше признаки, дольше обучение.")
    print("\nNested CV: честная оценка качества ПОСЛЕ подбора гиперпараметров - внешний CV")
    print("оборачивает GridSearchCV, чтобы оценка не была оптимистичной из-за выбора по тому же CV.")

    # Сохраняем лучшую tuned-модель
    path = ARTIFACTS_DIR / "best_tuned_hgb_pipeline.joblib"
    joblib.dump(randomized.best_estimator_, path)
    print(f"\nЛучшая tuned-модель сохранена: {path}")

    # =====================================================================
    # 5. ШПАРГАЛКА
    # =====================================================================
    section("Шпаргалка: ансамбли и тюнинг")
    print(
        """
  Bagging (RandomForest) - строит много деревьев на bootstrap-выборках и усредняет;
        снижает variance, устойчив к выбросам, почти не требует тюнинга.
  Boosting (GradientBoosting/HistGB) - последовательно добавляет слабые модели,
        исправляя ошибки; снижает bias, обычно топ по качеству на табличных данных.
  Voting (hard/soft)     - простое голосование разных моделей; soft использует
        вероятности и обычно лучше; помогает при разнообразии моделей.
  Stacking               - мета-модель на out-of-fold предсказаниях базовых моделей;
        мощно, но дороже и требует аккуратной настройки cv, чтобы не переобучиться.
  Blending               - как stacking, но на holdout-выборке (проще, меньше данных).

ПОДБОР ГИПЕРПАРАМЕТРОВ:
  - всегда внутри Pipeline, чтобы препроцессинг переобучался на фолдах;
  - сначала грубый RandomizedSearch по широким диапазонам, затем GridSearch вокруг лучших;
  - метрика в GridSearch должна совпадать с бизнес-целью (ROC-AUC, F1, recall...);
  - refit=True дотюнивает лучшую модель на всём train;
  - test не участвует в выборе параметров;
  - следите за временем: n_jobs=-1, меньше фолдов/итераций для черновика;
  - для маленьких данных используйте nested CV для честной оценки.

ТИПИЧНЫЕ ОШИБКИ:
  - тюнить гиперпараметры по test;
  - сделать GridSearch по препроцессору вне Pipeline (утечка);
  - оптимизировать accuracy при дисбалансе;
  - ожидать, что ансамбль всегда лучше одиночной модели;
  - забыть про time-based split в задачах с временем.
        """
    )


if __name__ == "__main__":
    main()
