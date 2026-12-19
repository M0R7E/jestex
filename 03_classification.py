# -*- coding: utf-8 -*-
"""03. Классификация: бинарная и многоклассовая.

Классификация предсказывает КЛАСС (категорию): уйдёт ли клиент, придёт ли письмо
в спам, какой диагноз/тип обращения. Модель выдаёт вероятности классов; класс
получается сравнением вероятности с порогом (по умолчанию 0.5).

Что демонстрируется:
  1. Сравнение 8 моделей через кросс-валидацию на train (честно, без test).
  2. Dummy-базовая линия - с ней сравниваем все модели.
  3. Метрики: accuracy, precision, recall, F1, ROC-AUC, PR-AUC.
  4. Подбор порога классификации по out-of-fold вероятностям (не по test!).
  5. Confusion matrix, ROC- и PR-кривые, отчёт classification_report.
  6. Многоклассовая классификация (wine, 3 класса) и macro/weighted метрики.

Запуск: python 03_classification.py
"""

from __future__ import annotations

import warnings
from importlib import import_module

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_wine
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from common import FIGURES_DIR, RANDOM_STATE, ensure_dirs, savefig, section

prep = import_module("02_preprocessing")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)


def build_models() -> dict[str, Pipeline]:
    """Каждая модель обёрнута в Pipeline с препроцессингом.

    Pipeline - это единый объект: imputer -> scaler -> onehot -> модель.
    Кросс-валидация и GridSearch обучают препроцессор заново на каждом фолде,
    поэтому утечки между фолдами нет.
    """
    return {
        "Dummy (prior)": Pipeline(
            [("prep", prep.build_preprocessor()), ("model", DummyClassifier(strategy="prior"))]
        ),
        "LogisticRegression": Pipeline(
            [
                ("prep", prep.build_preprocessor()),
                (
                    "model",
                    LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
                ),
            ]
        ),
        "KNN (k=15)": Pipeline(
            [
                ("prep", prep.build_preprocessor()),
                ("model", KNeighborsClassifier(n_neighbors=15, weights="distance")),
            ]
        ),
        "SVC (RBF)": Pipeline(
            [
                ("prep", prep.build_preprocessor()),
                (
                    "model",
                    SVC(
                        kernel="rbf",
                        C=1.0,
                        gamma="scale",
                        probability=True,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "GaussianNB": Pipeline(
            [("prep", prep.build_preprocessor()), ("model", GaussianNB())]
        ),
        "DecisionTree (depth=5)": Pipeline(
            [
                ("prep", prep.build_preprocessor()),
                (
                    "model",
                    DecisionTreeClassifier(
                        max_depth=5, min_samples_leaf=10, class_weight="balanced", random_state=RANDOM_STATE
                    ),
                ),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("prep", prep.build_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=3,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("prep", prep.build_preprocessor()),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        learning_rate=0.05,
                        max_iter=250,
                        max_leaf_nodes=15,
                        l2_regularization=1.0,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def print_model_guide() -> None:
    print(
        """
КОГДА КАКУЮ МОДЕЛЬ БРАТЬ (табличные данные):
  LogisticRegression  - быстрый интерпретируемый baseline, линейная граница,
                        хорошо с масштабированными признаками и много признаков.
  KNN                 - простая нелинейная модель, мало данных/признаков;
                        чувствительна к масштабу, проклятию размерности, медленная на predict.
  SVC (RBF)           - сильна на малых/средних данных, нелинейные границы;
                        плохо масштабируется на сотни тысяч объектов, нужен scaler.
  GaussianNB          - очень быстрый вероятностный baseline, независимость признаков;
                        часто недооценён для текстов/малых данных.
  DecisionTree        - правила, интерпретируемость, нелинейность;
                        одинокое дерево легко переобучается.
  RandomForest        - надёжный универсал для табличных данных, устойчив к выбросам,
                        не требует масштабирования, хорошо работает "из коробки".
  HistGradientBoosting- обычно лучший по качеству на табличных данных среднего/большого
                        размера, есть ранняя остановка; чувствителен к подбору lr/depth.
  Dummy               - ОБЯЗАТЕЛЬНАЯ базовая линия: если модель не лучше Dummy,
                        она бесполезна.

Метрики при дисбалансе:
  accuracy         - обманчива при дисбалансе;
  precision        - из предсказанных "1" сколько реально "1" (цена ложной тревоги);
  recall           - из реальных "1" сколько нашли (цена пропуска);
  F1               - гармоническое среднее precision и recall;
  ROC-AUC          - ранжирование в целом, устойчивее к порогу;
  PR-AUC (AP)      - информативнее ROC-AUC при сильном дисбалансе.
        """
    )


def main() -> None:
    ensure_dirs()
    rng = np.random.default_rng(RANDOM_STATE)

    # =====================================================================
    # 1. ДАННЫЕ И SPLIT
    # =====================================================================
    section("1. Данные churn: split и дисбаланс")
    X, y = prep.load_churn_clean()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"train={X_train.shape}, test={X_test.shape}, доля churn=1 в train={y_train.mean():.3f}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
        "accuracy": "accuracy",
    }
    models = build_models()

    # =====================================================================
    # 2. КРОСС-ВАЛИДАЦИЯ: СРАВНЕНИЕ МОДЕЛЕЙ ТОЛЬКО НА TRAIN
    # =====================================================================
    section("2. Сравнение моделей (5-fold StratifiedKFold на train)")
    rows = []
    for name, pipe in models.items():
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        row = {"model": name}
        for metric in scoring:
            row[metric] = res[f"test_{metric}"].mean()
            row[f"{metric}_std"] = res[f"test_{metric}"].std()
        row["fit_time"] = res["fit_time"].mean()
        rows.append(row)

    results = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    display_cols = ["model", "roc_auc", "pr_auc", "f1", "precision", "recall", "accuracy", "fit_time"]
    print(results[display_cols].round(3).to_string(index=False))
    print("\nROC-AUC и F1 - среднее по 5 фолдам; разброс смотрите в results['..._std'].")
    print("Модель выбираем по CV, а НЕ по test. Test используем один раз в конце.")

    # График сравнения моделей
    plot_df = results.sort_values("roc_auc")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.barh(plot_df["model"], plot_df["roc_auc"], xerr=plot_df["roc_auc_std"], color="#4c78a8", alpha=0.85)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("ROC-AUC (CV, mean +/- std)")
    ax.set_title("Сравнение моделей классификации")
    savefig(fig, "classification_model_comparison.png")

    # =====================================================================
    # 3. ВЫБОР ЛУЧШЕЙ МОДЕЛИ И ПОДБОР ПОРОГА ПО OOF-ПРЕДСКАЗАНИЯМ
    # =====================================================================
    section("3. Лучшая модель по CV ROC-AUC и подбор порога")
    best_name = results.iloc[0]["model"]
    print(f"Лучшая по CV ROC-AUC: {best_name}")
    best_pipe = models[best_name]

    # Out-of-fold вероятности на train: каждый объект предсказан моделью,
    # которая его НЕ видела. На них можно честно подбирать порог.
    oof_proba = cross_val_predict(best_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    print(f"OOF ROC-AUC: {roc_auc_score(y_train, oof_proba):.3f}")

    thresholds = np.arange(0.05, 0.96, 0.01)
    f1_scores = [f1_score(y_train, (oof_proba >= t).astype(int)) for t in thresholds]
    best_threshold = float(thresholds[int(np.argmax(f1_scores))])
    best_oof_f1 = float(np.max(f1_scores))
    print(f"Порог по умолчанию 0.50 -> OOF F1={f1_score(y_train, (oof_proba >= 0.5).astype(int)):.3f}")
    print(f"Оптимальный порог по OOF (max F1): {best_threshold:.2f} -> OOF F1={best_oof_f1:.3f}")
    print("Порог - это бизнес-решение: если пропуск ушедшего клиента дороже звонка,")
    print("снижайте порог (выше recall), если ложные срабатывания дороги - повышайте.")

    # Финальное обучение на всём train и ОДНА оценка на test
    final_model = clone(best_pipe).fit(X_train, y_train)
    test_proba = final_model.predict_proba(X_test)[:, 1]
    pred_default = (test_proba >= 0.5).astype(int)
    pred_tuned = (test_proba >= best_threshold).astype(int)

    def metrics_row(y_true, y_pred, proba):
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, proba),
            "pr_auc": average_precision_score(y_true, proba),
        }

    metrics_test = pd.DataFrame(
        {
            "порог 0.50": metrics_row(y_test, pred_default, test_proba),
            f"порог {best_threshold:.2f}": metrics_row(y_test, pred_tuned, test_proba),
        }
    )
    print("\nМетрики на TEST (единственная финальная оценка):")
    print(metrics_test.round(3).to_string())

    print("\nConfusion matrix на test (порог 0.50):")
    cm = confusion_matrix(y_test, pred_default)
    print(pd.DataFrame(cm, index=["true 0", "true 1"], columns=["pred 0", "pred 1"]).to_string())
    print("\nClassification report (порог 0.50):")
    print(classification_report(y_test, pred_default, digits=3, zero_division=0))

    # =====================================================================
    # 4. ГРАФИКИ ROC, PR И CONFUSION MATRIX
    # =====================================================================
    section("4. Визуализация качества")
    fpr, tpr, _ = roc_curve(y_test, test_proba)
    precision, recall, _ = precision_recall_curve(y_test, test_proba)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(fpr, tpr, label=f"{best_name}, AUC={roc_auc_score(y_test, test_proba):.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", label="случайный классификатор")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].set_title("ROC-кривая")
    axes[0].legend()

    axes[1].plot(recall, precision, label=f"PR-AUC={average_precision_score(y_test, test_proba):.3f}")
    axes[1].axhline(y_test.mean(), linestyle="--", color="gray", label=f"доля 1={y_test.mean():.2f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall кривая")
    axes[1].legend()
    savefig(fig, "classification_roc_pr.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ConfusionMatrixDisplay(cm, display_labels=["0", "1"]).plot(ax=axes[0], colorbar=False, cmap="Blues")
    axes[0].set_title("Порог 0.50")
    cm_tuned = confusion_matrix(y_test, pred_tuned)
    ConfusionMatrixDisplay(cm_tuned, display_labels=["0", "1"]).plot(ax=axes[1], colorbar=False, cmap="Blues")
    axes[1].set_title(f"Порог {best_threshold:.2f}")
    savefig(fig, "classification_confusion.png")
    print(f"Графики сохранены в {FIGURES_DIR}")

    # =====================================================================
    # 5. КАЛИБРОВКА ВЕРОЯТНОСТЕЙ (коротко)
    # =====================================================================
    section("5. Калибровка вероятностей (зачем и когда)")
    calibrated = CalibratedClassifierCV(
        clone(best_pipe), method="isotonic", cv=3
    ).fit(X_train, y_train)
    cal_proba = calibrated.predict_proba(X_test)[:, 1]
    print(f"Brier score без калибровки: {np.mean((test_proba - y_test) ** 2):.4f}")
    print(f"Brier score с калибровкой:  {np.mean((cal_proba - y_test) ** 2):.4f}")
    print("Если вероятность используется как риск (кредитный скоринг, цена ошибки),")
    print("вероятности должны быть откалиброваны. class_weight='balanced', oversampling")
    print("и SVM/RandomForest искажают вероятности; калибровка (isotonic/Platt) помогает.")
    print("Без class_weight LogisticRegression обычно откалибрована лучше остальных.")

    # =====================================================================
    # 6. МНОГОКЛАССОВАЯ КЛАССИФИКАЦИЯ
    # =====================================================================
    section("6. Многоклассовая классификация: wine (3 класса)")
    wine = load_wine(as_frame=True)
    Xw, yw = wine.data, wine.target
    Xw_train, Xw_test, yw_train, yw_test = train_test_split(
        Xw, yw, test_size=0.25, random_state=RANDOM_STATE, stratify=yw
    )
    wine_models = {
        "LogReg": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
            ]
        ),
        "SVC (RBF)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", SVC(kernel="rbf", C=2.0, probability=True, random_state=RANDOM_STATE)),
            ]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    }
    cv_wine = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows_w = []
    for name, model in wine_models.items():
        res = cross_validate(model, Xw_train, yw_train, cv=cv_wine, scoring="f1_macro")
        rows_w.append({"model": name, "f1_macro_cv": res["test_score"].mean(), "std": res["test_score"].std()})
    wine_res = pd.DataFrame(rows_w).sort_values("f1_macro_cv", ascending=False)
    print(wine_res.round(3).to_string(index=False))

    best_wine_name = wine_res.iloc[0]["model"]
    best_wine = clone(wine_models[best_wine_name]).fit(Xw_train, yw_train)
    wine_pred = best_wine.predict(Xw_test)
    print(f"\nЛучшая модель: {best_wine_name}")
    print(f"Accuracy на test: {accuracy_score(yw_test, wine_pred):.3f}")
    print(f"F1 macro: {f1_score(yw_test, wine_pred, average='macro'):.3f} "
          f"(среднее F1 по классам, все классы равноправны)")
    print(f"F1 weighted: {f1_score(yw_test, wine_pred, average='weighted'):.3f} "
          f"(взвес по числу объектов класса)")
    print("\nClassification report (wine):")
    print(classification_report(yw_test, wine_pred, digits=3))

    # =====================================================================
    # 7. ШПАРГАЛКА
    # =====================================================================
    section("Шпаргалка по классификации")
    print_model_guide()
    print(
        """
ТИПИЧНЫЕ ОШИБКИ:
  - смотреть только на accuracy при дисбалансе;
  - подбирать порог/гиперпараметры по test;
  - делать fit препроцессора до split;
  - забыть stratify на маленьких/несбалансированных данных;
  - удалять "неудобные" классы или дубликаты после split;
  - использовать accuracy для вероятностей: нужны log_loss/Brier/калибровка;
  - для мультикласса путать micro/macro/weighted усреднение.
        """
    )


if __name__ == "__main__":
    main()
