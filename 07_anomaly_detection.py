# -*- coding: utf-8 -*-
"""07. Поиск аномалий (обучение без учителя).

Аномалия - объект, сильно отличающийся от большинства: мошенническая транзакция,
сбой датчика, брак, подозрительный вход. Разметка обычно отсутствует или есть
у мизерной доли объектов, поэтому используют unsupervised-подходы.

Что демонстрируется:
  1. Признаки транзакций: лог суммы, час, число операций за день, зарубежная, онлайн.
  2. IsolationForest, LocalOutlierFactor, OneClassSVM, EllipticEnvelope.
  3. Оценка качества по скрытой разметке is_fraud: precision/recall/F1, ROC-AUC, PR-AUC.
  4. Влияние contamination (ожидаемой доли аномалий) на precision/recall.
  5. Когда какой детектор аномалий использовать и типичные ошибки.

ВАЖНО ПРО ЧЕСТНОСТЬ: в реальной задаче меток нет, поэтому нельзя выбирать модель
и contamination по F1 на is_fraud. Здесь разметка используется только как
"учительский" способ показать, насколько методы работают. На практике порог
выбирают по бизнес-стоимости проверки/пропуска и по доле объектов в топе.

Запуск: python 07_anomaly_detection.py
"""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from common import RANDOM_STATE, ensure_dirs, load_csv, savefig, section

CONTAMINATION = 0.03  # ожидаемая доля аномалий (истинная ~2.4%)
# EllipticEnvelope на негауссовых данных может сыпать предупреждениями о
# детерминанте - для учебного вывода глушим только этот RuntimeWarning.
warnings.filterwarnings("ignore", message="Determinant has increased", category=RuntimeWarning)


def main() -> None:
    ensure_dirs()
    df = load_csv("transactions.csv")
    y_true = df["is_fraud"].astype(int).to_numpy()

    # =====================================================================
    # 1. ПРИЗНАКИ И МАСШТАБИРОВАНИЕ
    # =====================================================================
    section("1. Данные и подготовка признаков")
    print(df.head().to_string(index=False))
    print(f"\nВсего транзакций: {len(df)}, известно мошеннических: {y_true.sum()} ({y_true.mean() * 100:.2f}%)")
    print("\nМошеннические транзакции обычно: крупная сумма, ночь, за рубежом, онлайн.")
    print("Сумма имеет тяжёлый хвост, поэтому логарифмируем её: log1p(amount).")

    X = pd.DataFrame(
        {
            "log_amount": np.log1p(df["amount"]),
            "hour": df["hour"],
            "tx_per_day": df["tx_per_day"],
            "is_foreign": df["is_foreign"],
            "is_online": df["is_online"],
        }
    )
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print(f"После StandardScaler: {X_scaled.shape}, среднее ~0, std ~1.")
    print("IsolationForest масштаб не важен, а LOF/OneClassSVM/EllipticEnvelope")
    print("чувствительны к масштабу и выбросам, поэтому для них scaler обязателен.")

    # =====================================================================
    # 2. МОДЕЛИ ПОИСКА АНОМАЛИЙ
    # =====================================================================
    section("2. Обучение детекторов аномалий (contamination=0.03)")
    models = {
        "IsolationForest": IsolationForest(
            n_estimators=300,
            max_samples="auto",
            contamination=CONTAMINATION,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "LocalOutlierFactor": LocalOutlierFactor(
            n_neighbors=35, contamination=CONTAMINATION, novelty=False, n_jobs=-1
        ),
        "OneClassSVM (RBF)": OneClassSVM(kernel="rbf", nu=CONTAMINATION, gamma="scale"),
        "EllipticEnvelope": EllipticEnvelope(contamination=CONTAMINATION, random_state=RANDOM_STATE),
    }

    results = {}
    rows = []
    for name, model in models.items():
        if name == "LocalOutlierFactor":
            raw_labels = model.fit_predict(X_scaled)  # -1 = аномалия, 1 = норма
            anomaly_score = -model.negative_outlier_factor_  # больше = аномальнее
        elif name == "IsolationForest":
            raw_labels = model.fit_predict(X_scaled)
            # score_samples: чем меньше, тем аномальнее -> минус даёт "чем больше, тем аномальнее"
            anomaly_score = -model.score_samples(X_scaled)
        else:
            model.fit(X_scaled)
            raw_labels = model.predict(X_scaled)
            anomaly_score = -model.decision_function(X_scaled)

        y_pred = (raw_labels == -1).astype(int)  # переводим в 1 = аномалия
        results[name] = {"model": model, "y_pred": y_pred, "score": anomaly_score}
        rows.append(
            {
                "метод": name,
                "precision": precision_score(y_true, y_pred, zero_division=0),
                "recall": recall_score(y_true, y_pred, zero_division=0),
                "f1": f1_score(y_true, y_pred, zero_division=0),
                "roc_auc": roc_auc_score(y_true, anomaly_score),
                "pr_auc": average_precision_score(y_true, anomaly_score),
                "найдено_%": y_pred.mean() * 100,
            }
        )
    table = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
    print(table.round(3).to_string(index=False))
    print("\nPR-AUC (average precision) важнее ROC-AUC при сильном дисбалансе:")
    print("доля мошенничества всего 2.4%, и ROC-AUC может быть обманчиво высоким.")
    print("Precision/Recall/F1 здесь посчитаны при фиксированном contamination=3%.")

    # =====================================================================
    # 3. СРАВНЕНИЕ И ЛУЧШАЯ МОДЕЛЬ
    # =====================================================================
    section("3. Лучший детектор по PR-AUC и матрица ошибок")
    best_name = table.iloc[0]["метод"]
    best = results[best_name]
    print(f"Лучший по PR-AUC: {best_name}")
    cm = confusion_matrix(y_true, best["y_pred"])
    print("\nConfusion matrix (1 = аномалия/мошенничество):")
    print(pd.DataFrame(cm, index=["true normal", "true fraud"], columns=["pred normal", "pred fraud"]).to_string())
    print("\nFalse Positive = обычная транзакция, которую зря отправили на проверку.")
    print("False Negative = пропущенное мошенничество (обычно дороже всего).")

    # График сравнения моделей
    plot_df = table.sort_values("pr_auc")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(plot_df))
    width = 0.36
    axes[0].barh(x - width / 2, plot_df["precision"], height=width, label="Precision", color="#4c78a8")
    axes[0].barh(x + width / 2, plot_df["recall"], height=width, label="Recall", color="#e45756")
    axes[0].set_yticks(x, plot_df["метод"])
    axes[0].set_title("Precision и Recall при contamination=3%")
    axes[0].legend()

    for name in ["IsolationForest", "LocalOutlierFactor", "OneClassSVM (RBF)"]:
        prec, rec, _ = precision_recall_curve(y_true, results[name]["score"])
        axes[1].plot(rec, prec, label=f"{name} (AP={average_precision_score(y_true, results[name]['score']):.2f})")
    axes[1].axhline(y_true.mean(), linestyle="--", color="gray", label=f"случайный (доля={y_true.mean():.3f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall кривые")
    axes[1].legend(fontsize=8)
    savefig(fig, "anomaly_detection_comparison.png")

    # =====================================================================
    # 4. ВЛИЯНИЕ CONTAMINATION НА ISOLATION FOREST
    # =====================================================================
    section("4. Как contamination влияет на Precision/Recall (IsolationForest)")
    print("contamination = ожидаемая доля аномалий. Меньше -> меньше флагов, выше precision;")
    print("больше -> выше recall, но больше ложных тревог. В реальности разметки нет,")
    print("поэтому ориентируются на долю проверяемых объектов и стоимость ошибок.")
    contam_rows = []
    for c in [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12]:
        iso = IsolationForest(
            n_estimators=300, contamination=c, random_state=RANDOM_STATE, n_jobs=-1
        )
        pred = (iso.fit_predict(X_scaled) == -1).astype(int)
        contam_rows.append(
            {
                "contamination": c,
                "flagged_%": pred.mean() * 100,
                "precision": precision_score(y_true, pred, zero_division=0),
                "recall": recall_score(y_true, pred, zero_division=0),
                "f1": f1_score(y_true, pred, zero_division=0),
            }
        )
    contam_df = pd.DataFrame(contam_rows)
    print(contam_df.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(contam_df["contamination"] * 100, contam_df["precision"], marker="o", label="Precision")
    ax.plot(contam_df["contamination"] * 100, contam_df["recall"], marker="s", label="Recall")
    ax.plot(contam_df["contamination"] * 100, contam_df["f1"], marker="^", label="F1")
    ax.set_xlabel("contamination, %")
    ax.set_ylabel("Метрика")
    ax.set_title("IsolationForest: цена и полнота vs contamination")
    ax.legend()
    savefig(fig, "anomaly_contamination_tradeoff.png")

    # =====================================================================
    # 5. ЕСЛИ РАЗМЕТКА ЕСТЬ: СРАВНЕНИЕ С SUPERVISED-ПОДХОДОМ
    # =====================================================================
    section("5. Если разметка есть, это уже классификация")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_scaled, y_true, test_size=0.25, random_state=RANDOM_STATE, stratify=y_true
    )
    sup = RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
    ).fit(X_tr, y_tr)
    sup_pred = sup.predict(X_te)
    sup_proba = sup.predict_proba(X_te)[:, 1]
    print(f"RandomForest (supervised) на test: precision={precision_score(y_te, sup_pred):.3f}, "
          f"recall={recall_score(y_te, sup_pred):.3f}, PR-AUC={average_precision_score(y_te, sup_proba):.3f}")
    print("С разметкой supervised обычно сильно точнее. Unsupervised нужен, когда меток")
    print("нет, аномалии неизвестного типа или нужен быстрый baseline без разметки.")

    # =====================================================================
    # 6. ШПАРГАЛКА
    # =====================================================================
    section("Шпаргалка: какой детектор аномалий выбрать")
    print(
        """
  IsolationForest     - универсальный быстрый baseline для табличных данных:
                        изолирует аномалии случайными разбиениями; не требует
                        масштабирования, хорошо работает на больших данных.
  LocalOutlierFactor  - аномалия = объект с меньшей локальной плотностью, чем соседи;
                        ловит локальные выбросы; нужен scaler, O(n^2) на больших данных;
                        для новых данных используйте novelty=True.
  OneClassSVM         - граница вокруг "нормальной" области; малые/средние данные,
                        чувствителен к gamma/nu и масштабу, плохо масштабируется.
  EllipticEnvelope    - предполагает, что нормальные данные ~ многомерная гауссиана;
                        быстрый, но ломается на негауссовых/мультимодальных данных.
  Autoencoder / GAN   - сложные нелинейные закономерности (изображения, временные ряды);
                        нужен deep learning и много нормальных данных.

ПРАКТИКА:
  - обучить несколько детекторов и сравнить по PR-AUC/Recall@K;
  - порог/contamination выбирать по стоимости ошибок и доле проверяемых объектов;
  - анализировать топ аномалий вручную (объяснимость: какие признаки выделились);
  - учитывать дрейф данных и периодически переобучать детектор;
  - не оценивать качество только по accuracy (99% normal -> accuracy 99% бесполезна).

ТИПИЧНЫЕ ОШИБКИ:
  - забыть масштабирование для LOF/OneClassSVM;
  - подбирать contamination по тестовой разметке и выдавать это за честную оценку;
  - обучать IsolationForest/LOF на данных с утечкой будущего;
  - путать знак anomaly score (больше = аномальнее);
  - считать, что "аномалия" = "мошенничество" (это лишь кандидаты на проверку).
        """
    )


if __name__ == "__main__":
    main()
