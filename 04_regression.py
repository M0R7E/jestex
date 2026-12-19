# -*- coding: utf-8 -*-
"""04. Регрессия: предсказание непрерывной величины.

Регрессия отвечает на вопрос "СКОЛЬКО?": цена квартиры, спрос, длительность
поездки, зарплата. В отличие от классификации метки нет - есть число.

Что демонстрируется:
  1. Pipeline для табличных данных: feature engineering + imputer + scaler + OHE
     и клиппирование выбросов, обученное ТОЛЬКО на train.
  2. Сравнение 9 моделей регрессии через 5-fold CV.
  3. Метрики MAE, MSE, RMSE, R2, MAPE и смысл каждой.
  4. Финальная оценка на test, графики "прогноз vs факт" и остатков.
  5. Интерпретация коэффициентов Ridge.
  6. Когда какую регрессионную модель использовать.

Запуск: python 04_regression.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from common import RANDOM_STATE, ensure_dirs, load_csv, savefig, section

NUMERIC = [
    "area",
    "rooms",
    "floor",
    "total_floors",
    "building_age",
    "distance_to_center",
]
CATEGORICAL = ["district", "renovation"]
ENGINEERED = ["rooms_per_area", "floor_ratio"]
TARGET = "price_thousand"


class HousingFeatureAdder(BaseEstimator, TransformerMixin):
    """Новые признаки: плотность комнат и относительный этаж."""

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        X["rooms_per_area"] = X["rooms"] / X["area"]
        X["floor_ratio"] = X["floor"] / X["total_floors"]
        return X

    def get_feature_names_out(self, input_features=None):
        base = list(input_features) if input_features is not None else list(self.feature_names_in_)
        return np.asarray(base + ENGINEERED, dtype=object)


class IQRClipper(BaseEstimator, TransformerMixin):
    """Клиппирует выбросы по границам Q1-1.5*IQR ... Q3+1.5*IQR, выученным на train.

    Это аналог sklearn.preprocessing.FunctionTransformer, но с обучением границ:
    на train.fit() запоминает границы, на test.transform() только применяет их.
    """

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        self.bounds_ = {}
        for col in self.columns:
            q1, q3 = X[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            self.bounds_[col] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        for col, (low, high) in self.bounds_.items():
            X[col] = X[col].clip(low, high)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else self.feature_names_in_, dtype=object)


def build_preprocessor() -> Pipeline:
    """Feature engineering -> клиппирование -> imputer/scaler/OHE."""
    num_pipe = Pipeline(
        [
            ("clip", IQRClipper(columns=["area"])),
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    columns = ColumnTransformer(
        [
            ("num", num_pipe, NUMERIC + ENGINEERED),
            ("cat", cat_pipe, CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline(
        [
            ("features", HousingFeatureAdder()),
            ("columns", columns),
        ]
    )


def build_models() -> dict[str, Pipeline]:
    """Модели регрессии. Каждая обёрнута в Pipeline с общим препроцессором.

    SVR обёрнут в TransformedTargetRegressor: RBF-SVR чувствительна к масштабу
    целевой переменной, поэтому y стандартизуется, а прогноз возвращается обратно.
    """
    svr = TransformedTargetRegressor(
        regressor=SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale"),
        transformer=StandardScaler(),
    )
    estimators = {
        "Dummy (mean)": DummyRegressor(strategy="mean"),
        "LinearRegression": LinearRegression(),
        "Ridge (alpha=10)": Ridge(alpha=10.0),
        "Lasso (alpha=10)": Lasso(alpha=10.0, max_iter=20000),
        "ElasticNet": ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=20000),
        "KNN (k=10)": KNeighborsRegressor(n_neighbors=10, weights="distance"),
        "SVR (RBF)": svr,
        "DecisionTree": DecisionTreeRegressor(max_depth=6, min_samples_leaf=10, random_state=RANDOM_STATE),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        ),
    }
    return {
        name: Pipeline([("prep", build_preprocessor()), ("model", model)])
        for name, model in estimators.items()
    }


def main() -> None:
    ensure_dirs()

    # =====================================================================
    # 1. ДАННЫЕ И SPLIT
    # =====================================================================
    section("1. Данные housing: split")
    df = load_csv("housing.csv").drop_duplicates().reset_index(drop=True)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"train={X_train.shape}, test={X_test.shape}")
    print(f"Цена (тыс. руб.): train mean={y_train.mean():.0f}, std={y_train.std():.0f}; "
          f"test mean={y_test.mean():.0f}")
    print("Для регрессии split без stratify; если данные упорядочены по времени,")
    print("используйте временной split (см. 08_time_series.py).")

    # =====================================================================
    # 2. КРОСС-ВАЛИДАЦИЯ МОДЕЛЕЙ
    # =====================================================================
    section("2. Сравнение моделей регрессии (5-fold KFold на train)")
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }
    models = build_models()
    rows = []
    for name, pipe in models.items():
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append(
            {
                "model": name,
                "MAE": -res["test_mae"].mean(),
                "RMSE": -res["test_rmse"].mean(),
                "R2": res["test_r2"].mean(),
                "fit_time": res["fit_time"].mean(),
            }
        )
    results = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    print(results.round(3).to_string(index=False))
    print("\nМетрики в тысячах рублей: MAE ~ средняя абсолютная ошибка,")
    print("RMSE сильнее штрафует большие промахи, R2 - доля объяснённой дисперсии.")

    plot_df = results.sort_values("RMSE", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].barh(plot_df["model"], plot_df["RMSE"], color="#e45756", alpha=0.85)
    axes[0].set_xlabel("RMSE (CV, тыс. руб.)")
    axes[0].set_title("RMSE: меньше - лучше")
    axes[1].barh(plot_df["model"], plot_df["R2"], color="#4c78a8", alpha=0.85)
    axes[1].set_xlabel("R2 (CV)")
    axes[1].set_title("R2: больше - лучше")
    savefig(fig, "regression_model_comparison.png")

    # =====================================================================
    # 3. ФИНАЛЬНАЯ МОДЕЛЬ И МЕТРИКИ НА TEST
    # =====================================================================
    section("3. Лучшая модель по CV RMSE и оценка на test")
    best_name = results.iloc[0]["model"]
    print(f"Лучшая модель по CV RMSE: {best_name}")
    final_model = clone(models[best_name]).fit(X_train, y_train)
    y_pred = final_model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred)
    metrics = pd.DataFrame(
        {"значение": [mae, mse, rmse, r2, mape]},
        index=["MAE (тыс. руб.)", "MSE ((тыс. руб.)^2)", "RMSE (тыс. руб.)", "R2", "MAPE (доля)"],
    )
    print(metrics.round(4).to_string())
    print("\nСмысл метрик:")
    print("  MAE  - средняя абсолютная ошибка, устойчива к выбросам, в тех же единицах.")
    print("  MSE  - квадрат ошибки, сильно наказывает большие промахи.")
    print("  RMSE - корень MSE, в тех же единицах, чувствительна к большим ошибкам.")
    print("  R2   - 1 - SS_res/SS_tot; 1 = идеал, 0 = уровень среднего, <0 = хуже среднего.")
    print("  MAPE - средняя относительная ошибка в %; осторожно при y около нуля.")
    print(f"\nИнтерпретация: модель ошибается в среднем на {mae:.0f} тыс. руб. "
          f"({mae / y_test.mean() * 100:.1f}% от средней цены).")

    # =====================================================================
    # 4. ГРАФИКИ: ПРОГНОЗ VS ФАКТ И ОСТАТКИ
    # =====================================================================
    section("4. Диагностика регрессии")
    residuals = np.asarray(y_test) - y_pred
    print(f"Остатки: mean={residuals.mean():.1f}, std={residuals.std():.1f}, "
          f"min={residuals.min():.1f}, max={residuals.max():.1f}")
    print("Если остатки имеют явную структуру (например, «воронку» или изгиб),")
    print("модель что-то не уловила: добавьте признаки/нелинейность/лог-преобразование.")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_test, y_pred, alpha=0.45, color="#4c78a8", s=20)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    axes[0].plot(lims, lims, "--", color="#e45756", label="идеальный прогноз")
    axes[0].set_xlabel("Факт, тыс. руб.")
    axes[0].set_ylabel("Прогноз, тыс. руб.")
    axes[0].set_title(f"Прогноз vs факт ({best_name})")
    axes[0].legend()
    axes[1].hist(residuals, bins=35, color="#f58518", edgecolor="white")
    axes[1].axvline(0, color="black", linestyle="--")
    axes[1].set_xlabel("Остаток (факт - прогноз)")
    axes[1].set_ylabel("Частота")
    axes[1].set_title("Распределение остатков")
    savefig(fig, "regression_actual_vs_pred.png")

    # =====================================================================
    # 5. ИНТЕРПРЕТАЦИЯ ЛИНЕЙНОЙ МОДЕЛИ (Ridge)
    # =====================================================================
    section("5. Коэффициенты Ridge: что влияет на цену")
    ridge_pipe = clone(models["Ridge (alpha=10)"]).fit(X_train, y_train)
    feature_names = ridge_pipe.named_steps["prep"].get_feature_names_out()
    coefs = ridge_pipe.named_steps["model"].coef_
    coef_series = pd.Series(coefs, index=feature_names).sort_values(key=np.abs, ascending=False)
    print("Топ-12 коэффициентов Ridge (признаки стандартизованы):")
    print(coef_series.head(12).round(1).to_string())
    print("\nКоэффициент = изменение цены (тыс. руб.) при росте признака на 1 стандартное")
    print("отклонение при прочих равных. Знак показывает направление связи.")
    print("Для one-hot категорий коэффициент сравнивает категорию с пропущенной базовой.")
    print("Важно: коррелирующие признаки делят вклад, поэтому 'важность' условна.")

    # =====================================================================
    # 6. ШПАРГАЛКА ПО РЕГРЕССИИ
    # =====================================================================
    section("Шпаргалка: когда какую регрессионную модель брать")
    print(
        """
  LinearRegression / Ridge - линейная зависимость, много признаков, нужна
        интерпретация. Ridge (L2) борется с мультиколлинеарностью и переобучением.
  Lasso / ElasticNet       - нужен отбор признаков (L1 зануляет коэффициенты),
        много шумных/коррелирующих признаков; ElasticNet сочетает L1 и L2.
  KNNRegressor             - локальная нелинейность, мало признаков; чувствителен
        к масштабу и выбросам, плохо работает в высокой размерности.
  SVR (RBF)                - малые/средние данные, сложная нелинейность; нужен
        scaler для X и масштаб target (TransformedTargetRegressor).
  DecisionTreeRegressor    - нелинейность и взаимодействия, интерпретируемые правила;
        легко переобучается, нужны max_depth/min_samples_leaf.
  RandomForestRegressor    - сильный универсал, устойчив к выбросам, не требует
        масштабирования; хуже экстраполирует за пределы train.
  HistGradientBoosting     - обычно лучший по качеству на табличных данных,
        ловит сложные взаимодействия; тюнить learning_rate/max_leaf_nodes/l2.

ТИПИЧНЫЕ ОШИБКИ:
  - считать метрики до обратного преобразования log/exp целевой переменной;
  - масштабировать target для SVR и забыть inverse_transform;
  - не проверить остатки (скрытая нелинейность, гетероскедастичность);
  - хвалиться R2=0.99 на синтетике с утечкой признака;
  - использовать accuracy/F1 для регрессии;
  - экстраполировать RandomForest/деревья далеко за диапазон train.
        """
    )


if __name__ == "__main__":
    main()
