# -*- coding: utf-8 -*-
"""12. Интерпретация модели, анализ ошибок и сохранение для продакшена.

Модель - это не только метрика. Нужно уметь:
  1. Объяснить, какие признаки влияют на прогноз (глобально и локально).
  2. Разобрать ошибки: где и почему модель ошибается.
  3. Сохранить ВЕСЬ Pipeline (препроцессинг + модель) и применить к сырым данным.

Что демонстрируется:
  - permutation importance на отложенной выборке (падение ROC-AUC при перемешивании);
  - коэффициенты LogisticRegression и odds ratio (интерпретируемая альтернатива);
  - Partial Dependence Plot (PDP) для числовых признаков;
  - анализ ложноположительных/ложноотрицательных объектов;
  - joblib.save/load, проверка схемы входных данных, предсказание для новых клиентов;
  - чек-лист внедрения и мониторинга.

Запуск: python 12_interpretation_and_deployment.py
"""

from __future__ import annotations

import warnings
from importlib import import_module

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from common import ARTIFACTS_DIR, RANDOM_STATE, ensure_dirs, savefig, section

prep = import_module("02_preprocessing")
warnings.filterwarnings("ignore", category=FutureWarning)


def main() -> None:
    ensure_dirs()
    X, y = prep.load_churn_clean()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # =====================================================================
    # 1. ОБУЧЕНИЕ МОДЕЛИ
    # =====================================================================
    section("1. Обучение модели (Pipeline: препроцессинг + HistGradientBoosting)")
    model = Pipeline(
        [
            ("prep", prep.build_preprocessor()),
            (
                "model",
                HistGradientBoostingClassifier(
                    learning_rate=0.05,
                    max_iter=200,
                    max_leaf_nodes=7,
                    l2_regularization=1.0,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    print(f"Test ROC-AUC: {roc_auc_score(y_test, proba):.3f}")
    print("\nClassification report:")
    print(classification_report(y_test, pred, digits=3, zero_division=0))

    # =====================================================================
    # 2. ГЛОБАЛЬНАЯ ИНТЕРПРЕТАЦИЯ: PERMUTATION IMPORTANCE
    # =====================================================================
    section("2. Permutation importance на test (ROC-AUC)")
    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=15,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    imp = pd.DataFrame(
        {
            "признак": X_test.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    print(imp.round(4).to_string(index=False))
    print("\nКак читать: на сколько в среднем падает ROC-AUC, если перемешать значения")
    print("признака (разрушить его связь с целью), оставив остальные как есть.")
    print("Важно: 1) importances могут быть отрицательными (шум); 2) коррелирующие")
    print("признаки делят вклад и занижают друг друга; 3) это не причинно-следственная связь.")
    print("Встроенную feature_importances_ у деревьев использовать осторожнее: она")
    print("смещена в сторону признаков с большим числом уникальных значений.")

    top = imp.head(10).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(top["признак"], top["importance_mean"], xerr=top["importance_std"], color="#4c78a8", alpha=0.85)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Падение ROC-AUC при перемешивании")
    ax.set_title("Permutation importance (10 главных признаков)")
    savefig(fig, "interpretation_permutation_importance.png")

    # =====================================================================
    # 3. ИНТЕРПРЕТИРУЕМАЯ АЛЬТЕРНАТИВА: КОЭФФИЦИЕНТЫ LOGREG
    # =====================================================================
    section("3. LogisticRegression: коэффициенты и odds ratio")
    logreg = Pipeline(
        [
            ("prep", prep.build_preprocessor()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
        ]
    ).fit(X_train, y_train)
    names = logreg.named_steps["prep"].get_feature_names_out()
    coefs = pd.Series(logreg.named_steps["model"].coef_[0], index=names)
    table = pd.DataFrame({"coef": coefs, "odds_ratio": np.exp(coefs)})
    table["abs_coef"] = table["coef"].abs()
    print("Топ-8 признаков, повышающих вероятность оттока (после one-hot):")
    print(table.sort_values("coef", ascending=False).head(8).drop(columns="abs_coef").round(3).to_string())
    print("\nТоп-8 признаков, снижающих вероятность оттока:")
    print(table.sort_values("coef").head(8).drop(columns="abs_coef").round(3).to_string())
    print("\nКоэффициенты относятся к стандартизованным числовым признакам и one-hot")
    print("категориям (сравнение с пропущенной базовой категорией).")
    print("Odds ratio > 1 увеличивает шансы оттока, < 1 - уменьшает.")
    print("Плюс LogReg: прозрачность. Минус: обычно ниже качество, чем у бустинга.")

    # =====================================================================
    # 4. PARTIAL DEPENDENCE: КАК ПРИЗНАК ВЛИЯЕТ НА ПРОГНОЗ
    # =====================================================================
    section("4. Partial Dependence Plot (PDP) для tenure_months и support_calls")
    # PDP в sklearn требует float-признаки (иначе ругается на целочисленные колонки)
    X_pdp = X_test.copy()
    X_pdp["tenure_months"] = X_pdp["tenure_months"].astype(float)
    X_pdp["support_calls"] = X_pdp["support_calls"].astype(float)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    PartialDependenceDisplay.from_estimator(
        model,
        X_pdp,
        features=["tenure_months", "support_calls"],
        kind="average",
        grid_resolution=25,
        ax=ax,
    )
    fig.suptitle("Partial dependence: средний прогноз вероятности оттока")
    savefig(fig, "interpretation_partial_dependence.png")
    print("PDP показывает среднее предсказание модели при изменении одного признака.")
    print("Например, с ростом срока обслуживания вероятность оттока обычно снижается,")
    print("а с ростом числа обращений в поддержку - растёт.")
    print("Ограничение: PDP предполагает независимость признаков; при сильной корреляции")
    print("строит нереалистичные комбинации. Для локальных объяснений используйте SHAP/LIME.")

    # =====================================================================
    # 5. АНАЛИЗ ОШИБОК
    # =====================================================================
    section("5. Error analysis: где ошибается модель")
    errors = X_test.copy()
    errors["true"] = y_test.to_numpy()
    errors["proba"] = proba
    errors["pred"] = pred
    errors["error_type"] = np.where(
        (errors["true"] == 1) & (errors["pred"] == 0),
        "False Negative (пропустили отток)",
        np.where((errors["true"] == 0) & (errors["pred"] == 1), "False Positive (ложная тревога)", "OK"),
    )
    print(errors.groupby("error_type").size().to_string())
    print("\nХудшие False Negative (модель была уверена, что клиент останется):")
    fn = errors[errors["error_type"].str.startswith("False Negative")].sort_values("proba").head(5)
    print(fn[["tenure_months", "contract_type", "support_calls", "monthly_charges", "true", "proba"]].round(2).to_string())
    print("\nХудшие False Positive (модель зря подозревает отток):")
    fp = errors[errors["error_type"].str.startswith("False Positive")].sort_values("proba", ascending=False).head(5)
    print(fp[["tenure_months", "contract_type", "support_calls", "monthly_charges", "true", "proba"]].round(2).to_string())
    print("\nЧто делать с ошибками: искать общие признаки (сегмент, канал, регион),")
    print("добавлять новые признаки/бизнес-правила, менять порог, собирать больше данных.")
    print("Ошибки на test - не повод менять модель вручную под каждый случай (переобучение),")
    print("а гипотезы для следующих итераций и новых признаков.")

    # =====================================================================
    # 6. СОХРАНЕНИЕ И ЗАГРУЗКА ДЛЯ ПРОДАКШЕНА
    # =====================================================================
    section("6. Сохранение Pipeline и предсказание для новых клиентов")
    path = ARTIFACTS_DIR / "churn_model.joblib"
    joblib.dump(model, path)
    print(f"Сохранено: {path}")

    loaded = joblib.load(path)
    new_clients = pd.DataFrame(
        [
            {
                "age": 29.0,
                "tenure_months": 3,
                "monthly_charges": 95.0,
                "total_charges": 280.0,
                "contract_type": "Месяц-в-месяц",
                "payment_method": "Электронный кошелёк",
                "support_calls": 4,
                "is_active": 1,
            },
            {
                "age": 55.0,
                "tenure_months": 60,
                "monthly_charges": 55.0,
                "total_charges": 3300.0,
                "contract_type": "Два года",
                "payment_method": "Банковский перевод",
                "support_calls": 0,
                "is_active": 1,
            },
            {
                "age": 41.0,
                "tenure_months": 14,
                "monthly_charges": 70.0,
                "total_charges": np.nan,
                "contract_type": "Год",
                "payment_method": "Банковская карта",
                "support_calls": 2,
                "is_active": 1,
            },
        ]
    )
    loaded_proba = loaded.predict_proba(new_clients)[:, 1]
    loaded_pred = (loaded_proba >= 0.5).astype(int)
    result_new = new_clients[["age", "tenure_months", "contract_type", "support_calls"]].copy()
    result_new["churn_proba"] = loaded_proba.round(3)
    result_new["churn_pred"] = loaded_pred
    print("\nПредсказания загруженной модели для новых клиентов (сырой DataFrame):")
    print(result_new.to_string(index=False))
    print("\nМодель сама применила FeatureAdder, imputer, scaler и one-hot - поэтому")
    print("на вход подаём исходные колонки в том же порядке/схеме, что и при обучении.")

    # =====================================================================
    # 7. ЧЕК-ЛИСТ ВНЕДРЕНИЯ И МОНИТОРИНГА
    # =====================================================================
    section("Чек-лист продакшена")
    print(
        """
  1. Сохраняйте весь Pipeline (preprocess + model), фиксируйте версии библиотек.
  2. Валидируйте вход: обязательные колонки, типы, допустимые категории, диапазоны.
  3. Обрабатывайте неизвестные категории (handle_unknown='ignore') и пропуски.
  4. Логируйте версию модели, входные признаки (без чувствительных данных) и прогнозы.
  5. Мониторьте качество (когда появляется разметка), drift признаков и target,
     долю пропусков, распределение вероятностей и жалобы пользователей.
  6. Переобучайте по расписанию/при деградации; храните несколько версий и rollback.
  7. A/B-тест / shadow deployment перед заменой модели в проде.
  8. Безопасность: joblib/pickle загружайте только из доверенных источников.
  9. Для API: оберните модель в FastAPI/Flask, добавьте /health и /predict,
     ограничьте размер батча и таймауты.
 10. Документируйте ограничения модели, метрики по сегментам и ответственного.

SHAP/LIME (если нужно локальное объяснение):
  SHAP показывает вклад каждого признака в конкретный прогноз (TreeExplainer для
  деревьев, LinearExplainer для линейных моделей); LIME строит локальную суррогатную
  модель. Это не causality, а инструмент объяснения и проверки гипотез.
        """
    )


if __name__ == "__main__":
    main()
