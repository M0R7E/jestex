# -*- coding: utf-8 -*-
"""02. Предобработка данных, feature engineering и Pipeline.

ГЛАВНОЕ ПРАВИЛО: split -> fit преобразований ТОЛЬКО на train -> transform на test.
Если заполнить пропуски средним или масштабировать признаки до split, то в
препроцессинг просочится информация из теста (data leakage) и оценка станет
оптимистичной.

ColumnTransformer + Pipeline:
  - разные преобразования для числовых и категориальных колонок;
  - один объект pipeline можно передавать в CV, GridSearchCV, сохранять joblib;
  - на новых данных автоматически применяются те же преобразования.

Здесь создаём переиспользуемые функции:
  load_churn_clean()   - чтение, удаление дубликатов, отделение X/y
  build_preprocessor() - полный препроцессор (feature engineering + imputer + scaling + OHE)
Их используют 03_classification.py, 11_ensembles_and_tuning.py и др.

Запуск: python 02_preprocessing.py
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import ARTIFACTS_DIR, RANDOM_STATE, ensure_dirs, load_csv, section

TARGET = "churn"
ID_COLUMN = "customer_id"
NUMERIC_FEATURES = ["age", "tenure_months", "monthly_charges", "total_charges", "support_calls", "is_active"]
CATEGORICAL_FEATURES = ["contract_type", "payment_method"]
ENGINEERED_FEATURES = ["charges_per_tenure", "calls_per_year"]


class FeatureAdder(BaseEstimator, TransformerMixin):
    """Добавляет бизнес-признаки. Работает с DataFrame, возвращает DataFrame.

    Feature engineering - создание новых признаков из существующих:
      charges_per_tenure = total_charges / (tenure + 1)  (средний чек на месяц стажа)
      calls_per_year     = support_calls / (tenure/12 + 1) (частота обращений)
    +1 в знаменателе защищает от деления на ноль.
    """

    def fit(self, X, y=None):
        # Запоминаем имена колонок, чтобы get_feature_names_out работал в Pipeline
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        X["charges_per_tenure"] = X["total_charges"] / (X["tenure_months"] + 1.0)
        X["calls_per_year"] = X["support_calls"] / (X["tenure_months"] / 12.0 + 1.0)
        return X

    def get_feature_names_out(self, input_features=None):
        base = list(input_features) if input_features is not None else list(self.feature_names_in_)
        return np.asarray(base + ENGINEERED_FEATURES, dtype=object)


def load_churn_clean():
    """Читает churn.csv, удаляет дубликаты и строки без цели, возвращает X и y.

    Строки с пропусками в признаках НЕ удаляем: их обработает imputer в Pipeline.
    """
    df = load_csv("churn.csv")
    df = df.drop_duplicates().reset_index(drop=True)
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)  # цель удаляем всегда
    X = df.drop(columns=[TARGET, ID_COLUMN])
    y = df[TARGET].astype(int)
    return X, y


def build_preprocessor() -> Pipeline:
    """Возвращает НЕобученный препроцессор.

    Числовые признаки:
      SimpleImputer(median) - медиана устойчива к выбросам;
      add_indicator=True    - добавляет бинарный флаг "пропуск был", иногда полезно;
      StandardScaler        - нужен для LogisticRegression, KNN, SVM, PCA, MLP.
                              Деревьям масштаб не нужен, но в общем pipeline не вредит.
    Категориальные признаки:
      SimpleImputer(most_frequent) - заполняем самой частой категорией;
      OneHotEncoder(handle_unknown="ignore") - неизвестная категория в test/new
      не роняет модель, а даёт нулевой вектор.
    """
    num_features = NUMERIC_FEATURES + ENGINEERED_FEATURES
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    columns = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_features),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[
            ("feature_engineering", FeatureAdder()),
            ("columns", columns),
        ]
    )


def main() -> None:
    ensure_dirs()

    # =====================================================================
    # 1. TRAIN/TEST SPLIT
    # =====================================================================
    section("1. Train/test split со стратификацией")
    X, y = load_churn_clean()
    print(f"После удаления дубликатов: {X.shape[0]} строк, {X.shape[1]} исходных признаков")
    print(f"Доля churn=1: {y.mean() * 100:.2f}%")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,  # сохраняет пропорцию классов в train и test
    )
    print(f"train: {X_train.shape}, test: {X_test.shape}")
    print(f"churn=1 в train: {y_train.mean() * 100:.2f}%, в test: {y_test.mean() * 100:.2f}%")
    print("\nПочему stratify: при дисбалансе случайный split может сильно перекосить")
    print("доли классов, особенно на маленьких выборках.")

    # =====================================================================
    # 2. FIT ТОЛЬКО НА TRAIN, TRANSFORM НА TEST
    # =====================================================================
    section("2. Обучение препроцессора только на train")
    preprocessor = build_preprocessor()
    X_train_prepared = preprocessor.fit_transform(X_train)
    X_test_prepared = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()
    print(f"Было признаков: {X_train.shape[1]}; стало после препроцессинга: {X_train_prepared.shape[1]}")
    print("\nИтоговые признаки:")
    for i, name in enumerate(feature_names, 1):
        print(f"  {i:2d}. {name}")

    # Посмотрим, что выучил imputer на train
    num_imputer = preprocessor.named_steps["columns"].named_transformers_["num"].named_steps["imputer"]
    print("\nМедианы, выученные на train (первые 6 числовых колонок):")
    for col, val in zip(NUMERIC_FEATURES, num_imputer.statistics_[: len(NUMERIC_FEATURES)]):
        print(f"  {col}: {val:.2f}")
    print("Эти же числа применяются к test. Пересчитывать их по test НЕЛЬЗЯ.")

    train_df = pd.DataFrame(X_train_prepared, columns=feature_names)
    print("\nПример преобразованных строк (первые 3, первые 6 признаков):")
    print(train_df.iloc[:3, :6].round(2).to_string())
    print(f"\nNaN после препроцессинга: train={np.isnan(X_train_prepared).sum()}, "
          f"test={np.isnan(X_test_prepared).sum()}")

    # =====================================================================
    # 3. ЧТО ДЕЛАТЬ С ВЫБРОСАМИ (демонстрация на housing)
    # =====================================================================
    section("3. Выбросы: клиппирование по обучающей выборке")
    house = load_csv("housing.csv").drop_duplicates().reset_index(drop=True)
    house_train, house_test = train_test_split(house, test_size=0.2, random_state=RANDOM_STATE)
    q1, q3 = house_train["area"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    clipped = house_test["area"].clip(lower, upper)
    print(f"Границы из train: [{lower:.1f}; {upper:.1f}] (Q1={q1:.1f}, Q3={q3:.1f})")
    print(f"Выбросов в train: {(house_train['area'] > upper).sum()}, в test: {(house_test['area'] > upper).sum()}")
    print(f"Максимум area в test до клиппирования: {house_test['area'].max():.1f}, после: {clipped.max():.1f}")
    print("Границы считаем ТОЛЬКО по train, иначе снова утечка.")

    # =====================================================================
    # 4. СОХРАНЕНИЕ ПРЕПРОЦЕССОРА
    # =====================================================================
    section("4. Сохранение обученного препроцессора")
    path = ARTIFACTS_DIR / "preprocessor_churn.joblib"
    joblib.dump(preprocessor, path)
    print(f"Сохранено: {path}")
    print("В продакшене сохраняют ВЕСЬ Pipeline (препроцессор + модель), а не отдельно.")
    print("Тогда на вход подаётся сырой DataFrame с теми же колонками.")

    # =====================================================================
    # 5. ШПАРГАЛКА ПО ПРЕДОБРАБОТКЕ
    # =====================================================================
    section("Шпаргалка: какой препроцессинг и когда")
    print(
        """
Дубликаты и строки с null (сначала ВСЕГДА смотрим, сколько их):
  - полные дубликаты: df.drop_duplicates() ДО split (иначе утечка train/test);
  - частичные дубликаты по ключу: df.duplicated(subset=["id"], keep=False);
    разные записи одного клиента/устройства НЕ удаляем - для них group/time split;
  - цель пропущена: df.dropna(subset=["target"]) - удаляем ВСЕГДА;
  - строки с null: df.dropna() / dropna(subset=[...]) / dropna(thresh=k) можно,
    только если пропусков мало (<1-5%), они случайны (MCAR) и данных достаточно;
    всегда печатайте, сколько строк и какой доли классов лишились;
  - в test/продакшене строки с null НЕ удаляем: их обрабатывает Pipeline.

Пропуски - стратегия по доле и типу (эвристика, не догма):
  0%       - ничего не делать;
  <1-5%    - удалить строки (если MCAR) ИЛИ импутировать; цель - всегда удалять;
  5-20%    - импутация + индикатор пропуска (add_indicator=True);
  20-40%   - импутация по группе/модели + индикатор, проверить связь с целью;
  >40-60%  - рассмотреть удаление признака, если он не критичен для бизнеса;
  >80-90%  - удалить колонку или оставить только флаг пропуска;
  числа: median (устойчиво к выбросам) или mean (если распределение симметрично);
  категории: most_frequent или отдельная категория "Unknown";
  группы: медиана/мода своей группы -> откат на глобальную статистику train;
  KNNImputer / IterativeImputer - когда пропусков 5-30% и признаки коррелируют;
  деревья/HistGradientBoosting умеют работать с NaN нативно, но индикатор пропуска
  и импутация помогают линейным моделям, KNN, SVM и нейросетям;
  если доля churn при пропуске и без него сильно различается - пропуск информативен
  (MAR/MNAR): обязательно сохраняйте индикатор, а не удаляйте строки;
  ВСЕ параметры импутации (медианы/моды/границы) обучаются ТОЛЬКО на train.

Масштабирование (ОБЯЗАТЕЛЬНО для моделей на расстояниях и градиентах):
  StandardScaler  - ноль-среднее, единичная дисперсия (линейные модели, SVM, PCA);
  MinMaxScaler    - [0, 1] (нейросети, когда нужны строгие границы);
  RobustScaler    - медиана/IQR, устойчив к выбросам.
  Деревья и бустинг на деревьях в масштабировании НЕ нуждаются.

Категории:
  OneHotEncoder  - номинальные признаки без порядка (тип контракта, город);
  OrdinalEncoder - если есть естественный порядок (низкий/средний/высокий);
  TargetEncoder  - много категорий и есть риск переобучения (только внутри CV!);
  FrequencyEncoder - заменять категорию её частотой (для древовидных моделей).

Выбросы:
  удалять только если это ошибка и строк мало; клиппировать по квантилям/IQR;
  логарифмировать скошенные положительные признаки log1p;
  использовать робастные модели (деревья) или метрики (MAE вместо MSE).

Дисбаланс классов:
  class_weight="balanced", stratify, подбор порога классификации,
  oversampling (SMOTE) только на train, undersampling, focal loss (в DL).
  НИКОГДА не делайте SMOTE до split и не аугментируйте test.
        """
    )


if __name__ == "__main__":
    main()
