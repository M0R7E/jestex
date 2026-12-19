# -*- coding: utf-8 -*-
"""ОПЦИОНАЛЬНО: градиентный бустинг в LightGBM, XGBoost и CatBoost.

Требуется: pip install lightgbm xgboost catboost (см. requirements-optional.txt).
Запуск: python extras/boosting_libraries.py

На табличных данных градиентный бустинг на деревьях - обычно лучший выбор.
Sklearn HistGradientBoosting (04_regression.py, 03_classification.py) уже даёт
сильный результат, но в соревнованиях и продакшене часто используют:
  LightGBM - быстрый, leaf-wise рост, отлично масштабируется на большие данные;
  XGBoost  - зрелый, надёжный, хорошая регуляризация и экосистема;
  CatBoost - нативная работа с категориями (ordered boosting), меньше тюнинга,
             обычно сильный старт "из коробки", но может быть медленнее.

Цель примера: показать единый Pipeline с препроцессингом и сравнить ROC-AUC на CV.
"""

from __future__ import annotations

import importlib
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42
warnings.filterwarnings("ignore", category=FutureWarning)

prep = importlib.import_module("02_preprocessing")


def main() -> None:
    try:
        from catboost import CatBoostClassifier
        from lightgbm import LGBMClassifier
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise SystemExit(
            "Не установлены опциональные библиотеки. Выполните:\n"
            "  pip install lightgbm xgboost catboost\n"
            f"Исходная ошибка: {exc}"
        )

    X, y = prep.load_churn_clean()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    # Каждая модель - внутри Pipeline с общим препроцессором из 02_preprocessing.py.
    # Для CatBoost категориальные признаки можно передавать нативно (cat_features),
    # но здесь для единого сравнения используется тот же one-hot препроцессинг.
    models = {
        "LightGBM": Pipeline(
            [
                ("prep", prep.build_preprocessor()),
                (
                    "model",
                    LGBMClassifier(
                        n_estimators=400,
                        learning_rate=0.05,
                        num_leaves=15,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                        verbosity=-1,
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("prep", prep.build_preprocessor()),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=400,
                        learning_rate=0.05,
                        max_depth=4,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="logloss",
                        tree_method="hist",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "CatBoost": Pipeline(
            [
                ("prep", prep.build_preprocessor()),
                (
                    "model",
                    CatBoostClassifier(
                        iterations=400,
                        learning_rate=0.05,
                        depth=5,
                        auto_class_weights="Balanced",
                        verbose=False,
                        random_seed=RANDOM_STATE,
                        thread_count=-1,
                    ),
                ),
            ]
        ),
    }

    rows = []
    for name, pipe in models.items():
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        rows.append(
            {
                "model": name,
                "roc_auc_cv": res["test_score"].mean(),
                "roc_auc_std": res["test_score"].std(),
                "roc_auc_test": roc_auc_score(y_test, proba),
                "fit_time": res["fit_time"].mean(),
            }
        )
    print(pd.DataFrame(rows).sort_values("roc_auc_cv", ascending=False).round(3).to_string(index=False))
    print(
        "\nВыводы:\n"
        "  - сравнивайте все три библиотеки на CV, а не верьте репутации;\n"
        "  - LightGBM обычно самый быстрый на больших данных;\n"
        "  - XGBoost удобен своей стабильностью и регуляризацией;\n"
        "  - CatBoost силён на категориальных признаках (попробуйте cat_features);\n"
        "  - не забудьте early_stopping на validation и подбор learning_rate/глубины.\n"
    )


if __name__ == "__main__":
    main()
