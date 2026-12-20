# -*- coding: utf-8 -*-
"""14. Групповые данные: групповой split, импутация по группам и групповая CV.

Когда у одного объекта несколько строк (устройство, пациент, пользователь, сессия),
случайное разбиение строк опасно: одинаковые/похожие записи одной группы попадут
и в train, и в test -> утечка групповой информации и завышенные метрики.
Правильно: все строки группы держим вместе.

Что демонстрируется:
  1. Данные telemetry.csv: 36 устройств (device_id) по 25 измерений, 3 класса state.
  2. Group split через StratifiedGroupKFold: train/test не пересекаются по device_id.
  3. GroupMedianImputer: пропуски заполняются медианой/модой своей группы, а если
     у группы нет данных - глобальной статистикой, выученной на train.
  4. QuantileWinsorizer: мягкое клиппирование хвостов на квантилях 0.5%/99.5%
     (границы обучаются только на train).
  5. OneHotEncoder(drop="first") - исключаем базовую категорию, чтобы не создавать
     линейно зависимые столбцы (ловушка dummy variable).
  6. GridSearchCV с StratifiedGroupKFold и передачей groups=... (не менее 3 моделей).
  7. Метрики на отложенной группе: accuracy, balanced accuracy, weighted/macro F1.

Запуск: python 14_grouped_data.py
"""

from __future__ import annotations

import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import ARTIFACTS_DIR, RANDOM_STATE, ensure_dirs, load_csv, savefig, section

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="'C' was deprecated.*", category=FutureWarning)

GROUP_COL = "device_id"
TARGET = "state"
NUMERIC = ["vibration_x", "vibration_y", "temperature", "pressure", "current"]
CATEGORICAL = ["operating_mode"]


class GroupMedianImputer(BaseEstimator, TransformerMixin):
    """Заполняет пропуски статистикой своей группы с откатом на глобальную.

    Числовые колонки: медиана группы -> общая медиана train.
    Категориальные: мода группы -> общая мода train.
    Параметры (медианы/моды) запоминаются в fit() ТОЛЬКО по train.
    """

    def __init__(self, group_col, numeric_cols, categorical_cols):
        self.group_col = group_col
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.global_medians_ = {c: float(X[c].median()) for c in self.numeric_cols}
        self.global_modes_ = {}
        self.group_modes_ = {}

        group_medians = X.groupby(self.group_col)[self.numeric_cols].median()
        # Если у группы все значения пропущены, колонка станет NaN -> откат на глобальную
        self.group_medians_ = group_medians.fillna(pd.Series(self.global_medians_))

        for col in self.categorical_cols:
            modes = X[col].mode(dropna=True)
            self.global_modes_[col] = modes.iloc[0] if len(modes) else "Unknown"
            group_mode = X.groupby(self.group_col)[col].agg(
                lambda s: s.mode().iloc[0] if len(s.mode()) else np.nan
            )
            self.group_modes_[col] = group_mode.fillna(self.global_modes_[col])
        return self

    def transform(self, X):
        X = X.copy()
        group_values = X[self.group_col]
        for col in self.numeric_cols:
            from_group = group_values.map(self.group_medians_[col])
            X[col] = X[col].fillna(from_group).fillna(self.global_medians_[col])
        for col in self.categorical_cols:
            from_group = group_values.map(self.group_modes_[col])
            X[col] = X[col].fillna(from_group).fillna(self.global_modes_[col])
        return X

    def get_feature_names_out(self, input_features=None):
        names = input_features if input_features is not None else self.feature_names_in_
        return np.asarray(names, dtype=object)


class QuantileWinsorizer(BaseEstimator, TransformerMixin):
    """Клиппирование выбросов по квантилям, границы считаются на train."""

    def __init__(self, columns, lower=0.005, upper=0.995):
        self.columns = columns
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.bounds_ = {}
        for col in self.columns:
            values = X[col].dropna().astype(float)
            self.bounds_[col] = tuple(values.quantile([self.lower, self.upper]).to_numpy())
        return self

    def transform(self, X):
        X = X.copy()
        for col, (low, high) in self.bounds_.items():
            X[col] = X[col].astype(float).clip(low, high)
        return X

    def get_feature_names_out(self, input_features=None):
        names = input_features if input_features is not None else self.feature_names_in_
        return np.asarray(names, dtype=object)


def build_preprocessor() -> Pipeline:
    """Групповая импутация -> винзоризация -> масштабирование/OHE(drop='first')."""
    numeric_pipe = Pipeline([("scaler", StandardScaler())])
    categorical_pipe = Pipeline(
        [
            (
                "onehot",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
            )
        ]
    )
    columns = ColumnTransformer(
        [
            ("num", numeric_pipe, NUMERIC),
            ("cat", categorical_pipe, CATEGORICAL),
        ],
        verbose_feature_names_out=False,
        remainder="drop",
    )
    return Pipeline(
        [
            ("group_imputer", GroupMedianImputer(GROUP_COL, NUMERIC, CATEGORICAL)),
            ("winsorizer", QuantileWinsorizer(NUMERIC, lower=0.005, upper=0.995)),
            ("columns", columns),
        ]
    )


def load_category(df: pd.DataFrame):
    """Возвращает X (с device_id, без target), y, groups."""
    X = df.drop(columns=[TARGET])
    return X, df[TARGET], df[GROUP_COL]


def split_by_groups(df: pd.DataFrame):
    """Первый фолд StratifiedGroupKFold: 75% устройств в train, 25% в test.

    Возвращает train_df, test_df. Группы не пересекаются, доли классов близки.
    """
    X, y, groups = load_category(df)
    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def main() -> None:
    ensure_dirs()
    df = load_csv("telemetry.csv")

    # =====================================================================
    # 1. ГРУППОВОЕ РАЗБИЕНИЕ
    # =====================================================================
    section("1. Данные и групповое разбиение (device_id)")
    print(f"Строк: {len(df)}, устройств: {df[GROUP_COL].nunique()}, "
          f"строк на устройство: {df.groupby(GROUP_COL).size().min()}..{df.groupby(GROUP_COL).size().max()}")
    print(f"Классы state: {df[TARGET].value_counts().to_dict()}")
    print(f"Пропуски: {df.isna().sum()[df.isna().sum() > 0].to_dict()}")

    # Показываем, что измерения одного устройства похожи (есть групповой эффект)
    by_device = df.groupby(GROUP_COL)[NUMERIC].mean()
    print("\nРазброс средних по устройствам vs общий std признаков (групповой эффект):")
    for col in NUMERIC[:3]:
        print(f"  {col:12s}: std средних по устройствам={by_device[col].std():.3f}, "
              f"общий std={df[col].std():.3f}")

    train_df, test_df = split_by_groups(df)
    train_groups = set(train_df[GROUP_COL])
    test_groups = set(test_df[GROUP_COL])
    print(f"\ntrain: {len(train_df)} строк, {len(train_groups)} устройств")
    print(f"test : {len(test_df)} строк, {len(test_groups)} устройств")
    print(f"Пересечение групп train/test: {len(train_groups & test_groups)} (должно быть 0)")
    print("Доли классов в train:", (train_df[TARGET].value_counts(normalize=True) * 100).round(1).to_dict())
    print("Доли классов в test :", (test_df[TARGET].value_counts(normalize=True) * 100).round(1).to_dict())
    print("\nПочему не random split строк: измерения одного устройства имеют общее")
    print("смещение датчиков; при случайном split устройство попадёт в обе выборки,")
    print("и модель фактически будет узнавать устройство, а не закономерность состояния.")

    X_train, y_train, groups_train = load_category(train_df)
    X_test, y_test, groups_test = load_category(test_df)

    # =====================================================================
    # 2. ПРЕДОБРАБОТКА ТОЛЬКО НА TRAIN
    # =====================================================================
    section("2. GroupMedianImputer, QuantileWinsorizer, OHE(drop='first')")
    preprocessor = build_preprocessor()
    X_train_prepared = preprocessor.fit_transform(X_train)
    X_test_prepared = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()
    print(f"Признаков после препроцессинга: {len(feature_names)}")
    print("Итоговые признаки:", list(feature_names))
    print("\nOne-hot с drop='first': базовая категория operating_mode_idle не создаётся,")
    print("остаются только operating_mode_intensive и operating_mode_standard.")
    print("Это защищает линейные модели от ловушки фиктивных переменных.")
    print(f"Пропусков после обработки: train={np.isnan(X_train_prepared).sum()}, "
          f"test={np.isnan(X_test_prepared).sum()}")

    winsorizer = preprocessor.named_steps["winsorizer"]
    print("\nГраницы винзоризации (0.5% .. 99.5%), выученные на train:")
    clipped_rows = []
    for col in NUMERIC:
        low, high = winsorizer.bounds_[col]
        before_test = test_df[col].dropna()
        n_clipped = int(((before_test < low) | (before_test > high)).sum())
        clipped_rows.append((col, round(low, 3), round(high, 3), n_clipped))
    print(pd.DataFrame(clipped_rows, columns=["признак", "нижняя", "верхняя", "clip_test"]).to_string(index=False))
    print("Винзоризация сохраняет строки и основную часть распределения, но ограничивает")
    print("экстремальные пики. Границы считаем ТОЛЬКО по train, иначе утечка.")

    # =====================================================================
    # 3. GRIDSEARCHCV С ГРУППОВОЙ CV
    # =====================================================================
    section("3. Настройка 3 моделей: GridSearchCV + StratifiedGroupKFold")
    group_cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
    model_grids = {
        "LogisticRegression": (
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            {"clf__class_weight": [None, "balanced"]},
        ),
        "RandomForest": (
            RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
            {"clf__max_depth": [None, 10], "clf__min_samples_leaf": [1, 3]},
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            {"clf__learning_rate": [0.05, 0.1], "clf__max_leaf_nodes": [15, 31]},
        ),
    }

    cv_rows = []
    tuned_models = {}
    for name, (estimator, grid) in model_grids.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("clf", estimator)])
        # groups=... обязателен, когда cv разбивает по группам
        search = GridSearchCV(
            pipe,
            param_grid=grid,
            scoring="f1_weighted",
            cv=group_cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train, groups=groups_train)
        tuned_models[name] = search.best_estimator_
        cv_rows.append(
            {
                "model": name,
                "cv_f1_weighted": search.best_score_,
                "cv_std": search.cv_results_["std_test_score"][search.best_index_],
                "n_candidates": len(search.cv_results_["params"]),
                "best_params": str(search.best_params_),
            }
        )
        print(f"[{name}] CV f1_weighted={search.best_score_:.4f}; params={search.best_params_}")

    cv_table = pd.DataFrame(cv_rows).sort_values("cv_f1_weighted", ascending=False)
    print("\nСводка по CV (на train, без test):")
    print(cv_table.to_string(index=False))
    print("\nВажно: в GridSearchCV передан groups=groups_train, а cv=StratifiedGroupKFold.")
    print("В каждом фолде валидация - новые устройства, не встречавшиеся в обучении.")

    # =====================================================================
    # 4. ОЦЕНКА НА ОТЛОЖЕННЫХ УСТРОЙСТВАХ
    # =====================================================================
    section("4. Оценка моделей на test (новые устройства)")
    test_rows = []
    for name, model in tuned_models.items():
        pred = model.predict(X_test)
        test_rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, pred),
                "balanced_accuracy": balanced_accuracy_score(y_test, pred),
                "f1_weighted": f1_score(y_test, pred, average="weighted"),
                "f1_macro": f1_score(y_test, pred, average="macro"),
            }
        )
    test_table = pd.DataFrame(test_rows).sort_values("f1_weighted", ascending=False).reset_index(drop=True)
    print(test_table.round(3).to_string(index=False))

    best_name = test_table.iloc[0]["model"]
    best_model = tuned_models[best_name]
    best_pred = best_model.predict(X_test)
    print(f"\nЛучшая модель по test weighted F1: {best_name}")
    print("\nClassification report лучшей модели:")
    print(classification_report(y_test, best_pred, digits=3))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    plot_df = test_table.sort_values("f1_weighted")
    x = np.arange(len(plot_df))
    ax.barh(x - 0.2, plot_df["f1_weighted"], height=0.4, label="F1 weighted", color="#4c78a8")
    ax.barh(x + 0.2, plot_df["balanced_accuracy"], height=0.4, label="Balanced accuracy", color="#54a24b")
    ax.set_yticks(x, plot_df["model"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Метрика на test")
    ax.set_title("Групповая модель: качество на новых устройствах")
    ax.legend()
    savefig(fig, "grouped_model_comparison.png")

    artifact = {"model": best_model, "model_name": best_name, "features": list(feature_names)}
    path = ARTIFACTS_DIR / "grouped_best_model.joblib"
    joblib.dump(artifact, path)
    print(f"\nЛучшая модель сохранена: {path}")

    # =====================================================================
    # 5. ШПАРГАЛКА
    # =====================================================================
    section("Шпаргалка: групповые данные")
    print(
        """
  GroupShuffleSplit / GroupKFold / StratifiedGroupKFold / LeaveOneGroupOut -
        разбиения, где одна группа (device_id, patient_id, user_id, session_id)
        целиком попадает в один фолд/выборку.
  StratifiedGroupKFold - компромисс: сохраняет и группы, и пропорции классов.
  GridSearchCV.fit(X, y, groups=groups) - обязательно передавать groups, если
        cv использует группы; иначе splitter не сможет корректно разбить.

  ИМПУТАЦИЯ ПО ГРУППАМ:
        медиана/мода своей группы -> глобальная медиана/мода train.
        Особенно полезна, когда внутри группы признаки стабильны (один датчик,
        один пациент), а между группами есть систематическое смещение.

  ВЫБРОСЫ:
        quantile-winsorization (0.5%/99.5%) сохраняет строки и ограничивает хвосты;
        IQR-правило и удаление строк используем, только если уверены, что это ошибка.

  КАТЕГОРИАЛЬНЫЕ:
        OneHotEncoder(drop="first") или drop="if_binary" убирает линейно зависимый
        столбец; для деревьев это не критично, для линейных моделей - важно.

  ТИПИЧНЫЕ ОШИБКИ:
        - random split строк при наличии групп (group leakage);
        - fit imputer/winsorizer/encoder на всём датасете до split;
        - забыть groups=... в GridSearchCV / cross_val_score;
        - удалять "выбросы" в показаниях датчиков, которые являются реальным сигналом;
        - оценивать качество только accuracy при дисбалансе классов.
        """
    )


if __name__ == "__main__":
    main()
