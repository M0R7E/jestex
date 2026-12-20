# -*- coding: utf-8 -*-
"""15. Анализ зависимостей признаков и многоклассовая классификация.

Что демонстрируется:
  1. Зависимости признак-признак (3 алгоритма):
       - корреляция Пирсона (линейная связь);
       - ранговая корреляция Спирмена (монотонная связь, устойчива к выбросам);
       - взаимная информация (mutual_info_regression) - любые, в т.ч. нелинейные связи.
     Строятся матрицы и тепловые карты, выводятся сильнейшие пары.
  2. Зависимости признак-цель (3 алгоритма):
       - ANOVA F-test (f_classif) - различие средних между классами;
       - mutual_info_classif - нелинейная информационная связь с классом;
       - важность признаков RandomForest (impurity importance) - многомерная нелинейная.
     Строится согласованный рейтинг (среднее рангов) и график.
  3. Многоклассовая классификация (3 класса: normal / warning / fault) на групповых
     данных: LogReg, SVC RBF, RandomForest, HistGradientBoosting.
  4. Метрики многокласса: accuracy, balanced accuracy, weighted/macro F1,
     ROC-AUC one-vs-rest по каждому классу + macro/weighted усреднение.
  5. ROC-кривые OvR для каждого класса и матрица ошибок лучшей модели.

ВАЖНО: зависимости и модели считаются на train-части (групповой split из
14_grouped_data.py); test используется только для финальной оценки.

Запуск: python 15_dependencies_and_multiclass.py
"""

from __future__ import annotations

import warnings
from importlib import import_module

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif, mutual_info_regression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from common import ARTIFACTS_DIR, RANDOM_STATE, ensure_dirs, load_csv, savefig, section

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="'C' was deprecated.*", category=FutureWarning)

grouped = import_module("14_grouped_data")


def mutual_info_matrix(X: pd.DataFrame, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Симметричная матрица попарной взаимной информации между признаками.

    Для каждой колонки оцениваем MI с остальными через kNN-оценщик
    mutual_info_regression и усредняем с транспонированной матрицей.
    """
    cols = list(X.columns)
    mat = np.zeros((len(cols), len(cols)), dtype=float)
    for i, col in enumerate(cols):
        others = [c for c in cols if c != col]
        values = mutual_info_regression(X[others], X[col], random_state=random_state)
        for other, val in zip(others, values):
            mat[i, cols.index(other)] = val
    mat = (mat + mat.T) / 2.0
    np.fill_diagonal(mat, 0.0)
    return pd.DataFrame(mat, index=cols, columns=cols)


def top_pairs(matrix: pd.DataFrame, k: int = 6, by_abs: bool = True) -> pd.DataFrame:
    """Топ-k пар признаков по силе связи (без диагонали и повторов)."""
    rows = []
    cols = list(matrix.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            rows.append((cols[i], cols[j], float(matrix.iloc[i, j])))
    df = pd.DataFrame(rows, columns=["feature_1", "feature_2", "value"])
    if by_abs:
        df["abs_value"] = df["value"].abs()
        df = df.sort_values("abs_value", ascending=False).drop(columns="abs_value")
    else:
        df = df.sort_values("value", ascending=False)
    return df.head(k).reset_index(drop=True)


def plot_heatmaps(pearson, spearman, mi_matrix, filename: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(19, 6))
    configs = [
        (pearson, "Пирсон (линейная связь)", "RdBu_r", -1, 1),
        (spearman, "Спирмен (монотонная связь)", "RdBu_r", -1, 1),
        (mi_matrix, "Взаимная информация (любая связь)", "viridis", 0, None),
    ]
    labels = list(pearson.columns)
    for ax, (matrix, title, cmap, vmin, vmax) in zip(axes, configs):
        data = matrix.to_numpy(dtype=float).copy()
        np.fill_diagonal(data, np.nan)
        im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(labels)), labels, rotation=75, ha="right", fontsize=8)
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.set_title(title)
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    savefig(fig, filename)


def ovr_auc(y_true, proba: np.ndarray, classes) -> tuple[dict, float, float]:
    """ROC-AUC one-vs-rest для каждого класса и macro/weighted усреднения."""
    y_true = np.asarray(y_true)
    per_class = {}
    supports = []
    for idx, cls in enumerate(classes):
        y_bin = (y_true == cls).astype(int)
        per_class[cls] = float(roc_auc_score(y_bin, proba[:, idx]))
        supports.append(int(y_bin.sum()))
    aucs = np.array([per_class[cls] for cls in classes], dtype=float)
    weights = np.array(supports, dtype=float)
    weighted = float(np.average(aucs, weights=weights)) if weights.sum() > 0 else float(np.mean(aucs))
    macro = float(np.mean(aucs))
    return per_class, macro, weighted


def main() -> None:
    ensure_dirs()
    df = load_csv("telemetry.csv")
    train_df, test_df = grouped.split_by_groups(df)

    X_train_raw, y_train, _ = grouped.load_category(train_df)
    X_test_raw, y_test, _ = grouped.load_category(test_df)

    # Препроцессинг из 14_grouped_data.py: групповая импутация, винзоризация,
    # масштабирование и OHE(drop='first'). Обучаем только на train.
    preprocessor = grouped.build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    feature_names = list(preprocessor.get_feature_names_out())
    X_train_df = pd.DataFrame(X_train, columns=feature_names)
    X_test_df = pd.DataFrame(X_test, columns=feature_names)
    print(f"train: {X_train_df.shape} (27 устройств), test: {X_test_df.shape} (9 устройств), "
          f"классов: {len(np.unique(y_train))}")

    # =====================================================================
    # 1. ЗАВИСИМОСТИ ПРИЗНАК-ПРИЗНАК
    # =====================================================================
    section("1. Зависимости между входными признаками (на train)")
    pearson = X_train_df.corr(method="pearson")
    spearman = X_train_df.corr(method="spearman")
    mi_matrix = mutual_info_matrix(X_train_df)

    for title, matrix, by_abs in [
        ("Пирсон (топ-6 по |r|)", pearson, True),
        ("Спирмен (топ-6 по |rho|)", spearman, True),
        ("Взаимная информация (топ-6)", mi_matrix, False),
    ]:
        print(f"\n{title}:")
        print(top_pairs(matrix, k=6, by_abs=by_abs).round(3).to_string(index=False))

    plot_heatmaps(pearson, spearman, mi_matrix, "dependencies_feature_feature.png")
    print(
        "\nКак читать:\n"
        "  Пирсон ловит только линейную связь; Спирмен - любую монотонную и устойчив\n"
        "  к выбросам; взаимная информация - немонотонные и нелинейные зависимости.\n"
        "  Сильные пары признаков => мультиколлинеарность: для линейных моделей нужна\n"
        "  регуляризация/отбор признаков, деревьям коррелирующие признаки не мешают.\n"
        "  MI обычно завышена на маленькой выборке и требует random_state."
    )

    # =====================================================================
    # 2. ЗАВИСИМОСТИ ПРИЗНАК-ЦЕЛЬ
    # =====================================================================
    section("2. Зависимости входных признаков с целевой переменной (на train)")
    f_values, p_values = f_classif(X_train, y_train)
    discrete_mask = [name.startswith("operating_mode_") for name in feature_names]
    mi_target = mutual_info_classif(
        X_train, y_train, discrete_features=discrete_mask, random_state=RANDOM_STATE
    )
    rf_analysis = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
    ).fit(X_train, y_train)
    rf_importance = rf_analysis.feature_importances_

    scores = pd.DataFrame(
        {
            "feature": feature_names,
            "anova_F": f_values,
            "anova_p": p_values,
            "mutual_info": mi_target,
            "rf_importance": rf_importance,
        }
    )
    for col in ["anova_F", "mutual_info", "rf_importance"]:
        scores[f"rank_{col}"] = scores[col].rank(ascending=False, method="average")
    scores["mean_rank"] = scores[
        ["rank_anova_F", "rank_mutual_info", "rank_rf_importance"]
    ].mean(axis=1)
    scores = scores.sort_values("mean_rank").reset_index(drop=True)
    scores.insert(0, "overall_rank", np.arange(1, len(scores) + 1))
    print("Согласованный рейтинг признаков (среднее рангов трёх методов):")
    show_cols = ["overall_rank", "feature", "anova_F", "mutual_info", "rf_importance", "mean_rank"]
    print(scores[show_cols].round(3).to_string(index=False))
    print(
        "\nANOVA F-test проверяет различие средних между классами (линейно, параметрически).\n"
        "mutual_info_classif ловит любые зависимости, включая нелинейные.\n"
        "RandomForest importance учитывает взаимодействия, но смещена к признакам\n"
        "с большим числом уникальных значений. Среднее рангов устойчивее одного метода.\n"
        "Важность признака - не причинно-следственная связь!"
    )

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    order = scores.sort_values("mean_rank", ascending=False)
    y_pos = np.arange(len(order))
    for ax, col, title, color in zip(
        axes,
        ["anova_F", "mutual_info", "rf_importance"],
        ["ANOVA F-test", "Mutual information", "RandomForest importance"],
        ["#4c78a8", "#54a24b", "#f58518"],
    ):
        ax.barh(y_pos, order[col], color=color, alpha=0.85)
        ax.set_yticks(y_pos, order["feature"], fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("Значение")
    savefig(fig, "dependencies_feature_target.png")

    # =====================================================================
    # 3. МНОГОКЛАССОВАЯ КЛАССИФИКАЦИЯ
    # =====================================================================
    section("3. Многоклассовые модели на отложенных устройствах")
    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "SVC (RBF)": SVC(
            kernel="rbf", C=5.0, gamma="scale", probability=True,
            class_weight="balanced", random_state=RANDOM_STATE
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
            l2_regularization=1.0, class_weight="balanced", random_state=RANDOM_STATE
        ),
    }

    rows = []
    fitted = {}
    for name, estimator in models.items():
        pipe = Pipeline([("prep", grouped.build_preprocessor()), ("clf", estimator)]).fit(
            X_train_raw, y_train
        )
        fitted[name] = pipe
        pred = pipe.predict(X_test_raw)
        proba = pipe.predict_proba(X_test_raw)
        classes = list(pipe.named_steps["clf"].classes_)
        per_class, auc_macro, auc_weighted = ovr_auc(y_test, proba, classes)
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, pred),
                "balanced_accuracy": balanced_accuracy_score(y_test, pred),
                "f1_weighted": f1_score(y_test, pred, average="weighted"),
                "f1_macro": f1_score(y_test, pred, average="macro"),
                "roc_auc_ovr_macro": auc_macro,
                "roc_auc_ovr_weighted": auc_weighted,
            }
        )
    metrics_table = pd.DataFrame(rows).sort_values("f1_weighted", ascending=False).reset_index(drop=True)
    print(metrics_table.round(4).to_string(index=False))
    print(
        "\nAccuracy = доля всех верных ответов; balanced accuracy = среднее recall по классам\n"
        "(полезна при дисбалансе). F1 macro = среднее F1 по классам, F1 weighted = с учётом\n"
        "размера классов. ROC-AUC OvR считается для каждого класса как one-vs-rest и\n"
        "усредняется по классам (macro) или по их поддержке (weighted)."
    )

    best_name = metrics_table.iloc[0]["model"]
    best_model = fitted[best_name]
    best_pred = best_model.predict(X_test_raw)
    proba_best = best_model.predict_proba(X_test_raw)
    classes_best = list(best_model.named_steps["clf"].classes_)
    per_class_auc, _, _ = ovr_auc(y_test, proba_best, classes_best)
    print(f"\nЛучшая модель по weighted F1: {best_name}")
    print("ROC-AUC OvR по классам:", {k: round(v, 4) for k, v in per_class_auc.items()})
    print("\nClassification report:")
    print(classification_report(y_test, best_pred, digits=3))

    # ROC-кривые OvR для каждого класса
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    for idx, cls in enumerate(classes_best):
        y_bin = (np.asarray(y_test) == cls).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, proba_best[:, idx])
        ax.plot(fpr, tpr, linewidth=2, label=f"{cls} (AUC={per_class_auc[cls]:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="случайный классификатор")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title(f"ROC-кривые one-vs-rest: {best_name}")
    ax.legend(loc="lower right")
    savefig(fig, "multiclass_roc_ovr.png")

    cm = confusion_matrix(y_test, best_pred, labels=classes_best)
    fig, ax = plt.subplots(figsize=(7, 5.8))
    ConfusionMatrixDisplay(cm, display_labels=classes_best).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Матрица ошибок: {best_name}")
    savefig(fig, "multiclass_confusion_matrix.png")

    artifact = {"model": best_model, "model_name": best_name, "features": feature_names}
    path = ARTIFACTS_DIR / "multiclass_best_model.joblib"
    joblib.dump(artifact, path)
    print(f"\nЛучшая многоклассовая модель сохранена: {path}")

    # =====================================================================
    # 4. ШПАРГАЛКА
    # =====================================================================
    section("Шпаргалка: зависимости и многоклассовые метрики")
    print(
        """
  Пирсон          - линейная связь, чувствителен к выбросам; r in [-1, 1].
  Спирмен         - монотонная связь на рангах, устойчив к выбросам.
  Mutual information - любая статистическая зависимость, непараметрическая;
                    mutual_info_regression (X-Y непрерывные), mutual_info_classif (X-класс).
  ANOVA f_classif - различие средних между классами; предполагает линейность/нормальность.
  RandomForest importance - многомерная нелинейная важность, но смещена к многозначным
                    признакам; permutation importance на test - честнее для модели.
  Среднее рангов   - устойчивый сводный рейтинг нескольких мер.

  Многокласс:
    OvR (one-vs-rest) - для каждого класса своя бинарная задача "этот класс или все остальные";
                        вероятности/решения собираются в матрицу (n_samples, n_classes).
    OvO (one-vs-one)  - бинарные пары классов; для k классов k*(k-1)/2 моделей (SVC внутри).
    ROC-AUC OvR       - усреднение бинарных AUC по классам: macro (равноправно) или
                        weighted (пропорционально числу объектов класса).
    F1 macro/weighted, balanced accuracy - при дисбалансе классов смотреть на них,
                        а не только на accuracy.
    Для ROC-кривых нужны вероятности (predict_proba) или решающие функции
    (decision_function, например у SVC). predict_proba у SVC требует probability=True.

  ТИПИЧНЫЕ ОШИБКИ:
    - считать корреляцию Пирсона доказательством отсутствия связи (нелинейность!);
    - делать вывод о причинности по важности признака;
    - усреднять multiclass ROC-AUC без указания multi_class/average;
    - оценивать зависимости на всём датасете, включая test;
    - забыть, что для k классов OvR ROC-кривых будет k штук.
        """
    )


if __name__ == "__main__":
    main()
