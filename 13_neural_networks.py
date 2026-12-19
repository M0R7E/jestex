# -*- coding: utf-8 -*-
"""13. Нейронные сети: MLP на табличных/пиксельных данных + когда нужен Deep Learning.

Sklearn MLPClassifier/MLPRegressor - это полносвязные нейросети (multilayer
perceptron). Они хорошо подходят для демонстрации основ DL, но для реальных
изображений/текста используют PyTorch/TensorFlow и специализированные архитектуры
(CNN, RNN, Transformer).

Что демонстрируется:
  1. Digits 8x8 (мини-«компьютерное зрение»): LogisticRegression vs MLP разной
     архитектуры vs SVC/HistGradientBoosting, 3-fold CV accuracy.
  2. Кривая обучения MLP (loss и validation accuracy по эпохам) + early stopping.
  3. Confusion matrix лучшей нейросети на test.
  4. MLPRegressor на задаче регрессии (цены квартир) vs Ridge.
  5. Когда Deep Learning оправдан, а когда табличный бустинг лучше.

Запуск: python 13_neural_networks.py
"""

from __future__ import annotations

import warnings
from importlib import import_module

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    mean_absolute_error,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import RANDOM_STATE, ensure_dirs, load_csv, savefig, section

reg = import_module("04_regression")
warnings.filterwarnings("ignore", category=FutureWarning)


def main() -> None:
    ensure_dirs()

    # =====================================================================
    # 1. ДАННЫЕ DIGITS (8x8)
    # =====================================================================
    section("1. Данные digits: 1797 изображений 8x8, 10 классов")
    digits = load_csv("digits.csv")
    X = digits.drop(columns=["target"]).to_numpy(dtype=float)
    y = digits["target"].astype(int).to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    print(f"train={X_train.shape}, test={X_test.shape}, классы={np.unique(y)}")
    print("Пиксели нормируются StandardScaler в Pipeline: нейросети чувствительны к масштабу.")
    print("Для изображений 28x28+ нужны CNN (свёртки), а не полносвязная сеть на пикселях.")

    # =====================================================================
    # 2. СРАВНЕНИЕ МОДЕЛЕЙ
    # =====================================================================
    section("2. Сравнение LogReg, SVC, HistGB и MLP (3-fold CV accuracy)")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    models = {
        "LogisticRegression": Pipeline(
            [("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE))]
        ),
        "SVC (RBF)": Pipeline(
            [("scaler", StandardScaler()), ("model", SVC(kernel="rbf", C=10.0, gamma="scale", random_state=RANDOM_STATE))]
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
        "MLP (32)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(32,),
                        activation="relu",
                        solver="adam",
                        alpha=1e-4,
                        learning_rate_init=1e-3,
                        max_iter=300,
                        early_stopping=True,
                        validation_fraction=0.1,
                        n_iter_no_change=10,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "MLP (128, 64)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        activation="relu",
                        solver="adam",
                        alpha=1e-3,
                        learning_rate_init=1e-3,
                        batch_size=64,
                        max_iter=300,
                        early_stopping=True,
                        validation_fraction=0.1,
                        n_iter_no_change=12,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }
    rows = []
    for name, model in models.items():
        res = cross_validate(
            model, X_train, y_train, cv=cv, scoring="accuracy", return_train_score=True, n_jobs=-1
        )
        rows.append(
            {
                "model": name,
                "train_acc": res["train_score"].mean(),
                "val_acc": res["test_score"].mean(),
                "val_std": res["test_score"].std(),
                "fit_time": res["fit_time"].mean(),
            }
        )
    table = pd.DataFrame(rows).sort_values("val_acc", ascending=False).reset_index(drop=True)
    print(table.round(3).to_string(index=False))
    print("\nНа маленьких табличных/пиксельных данных MLP не всегда лучше SVC/бустинга.")
    print("Нейросети выигрывают на больших данных и сложных структурах (изображения, текст, звук),")
    print("но требуют больше данных, времени, настройки и регуляризации.")

    plot_df = table.sort_values("val_acc")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.barh(plot_df["model"], plot_df["val_acc"], xerr=plot_df["val_std"], color="#4c78a8", alpha=0.85)
    ax.set_xlim(0.7, 1.0)
    ax.set_xlabel("Accuracy (CV)")
    ax.set_title("Классика vs нейросети на digits")
    savefig(fig, "mlp_model_comparison.png")

    # =====================================================================
    # 3. ОБУЧЕНИЕ ЛУЧШЕГО MLP И КРИВАЯ ОБУЧЕНИЯ
    # =====================================================================
    section("3. Кривая обучения MLP (128, 64)")
    mlp_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    activation="relu",
                    solver="adam",
                    alpha=1e-3,
                    learning_rate_init=1e-3,
                    batch_size=64,
                    max_iter=400,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=15,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    mlp_pipe.fit(X_train, y_train)
    mlp = mlp_pipe.named_steps["model"]
    test_pred = mlp_pipe.predict(X_test)
    print(f"Эпох обучено: {mlp.n_iter_}; лучшая internal validation accuracy: {mlp.best_validation_score_:.3f}")
    print(f"Test accuracy MLP: {accuracy_score(y_test, test_pred):.3f}")
    print("early_stopping сам делит train на train/validation внутри, test не трогается.")
    print("n_iter_no_change: если validation не улучшается N эпох - обучение останавливается.")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    axes[0].plot(range(1, len(mlp.loss_curve_) + 1), mlp.loss_curve_, color="#e45756", marker="o", markersize=3)
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("Loss (cross-entropy)")
    axes[0].set_title("Кривая функции потерь")
    if hasattr(mlp, "validation_scores_"):
        axes[1].plot(
            range(1, len(mlp.validation_scores_) + 1),
            mlp.validation_scores_,
            color="#54a24b",
            marker="o",
            markersize=3,
        )
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Validation accuracy")
    axes[1].set_title("Качество на внутренней валидации")
    savefig(fig, "mlp_learning_curve.png")

    fig, ax = plt.subplots(figsize=(7, 5.8))
    ConfusionMatrixDisplay.from_predictions(y_test, test_pred, ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("MLP (128, 64): матрица ошибок на test")
    savefig(fig, "mlp_confusion_matrix.png")

    # =====================================================================
    # 4. MLPREGRESSOR НА ЗАДАЧЕ РЕГРЕССИИ
    # =====================================================================
    section("4. MLPRegressor на housing (сравнение с Ridge)")
    house = load_csv("housing.csv").drop_duplicates().reset_index(drop=True)
    Xh = house.drop(columns=["price_thousand"])
    yh = house["price_thousand"]
    Xh_train, Xh_test, yh_train, yh_test = train_test_split(
        Xh, yh, test_size=0.2, random_state=RANDOM_STATE
    )
    ridge_pipe = Pipeline([("prep", reg.build_preprocessor()), ("model", Ridge(alpha=10.0))]).fit(
        Xh_train, yh_train
    )
    mlp_reg_pipe = Pipeline(
        [
            ("prep", reg.build_preprocessor()),
            (
                "model",
                MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    solver="adam",
                    alpha=1e-3,
                    learning_rate_init=1e-3,
                    batch_size=32,
                    max_iter=500,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=15,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    ).fit(Xh_train, yh_train)

    reg_rows = []
    for name, model in [("Ridge (alpha=10)", ridge_pipe), ("MLPRegressor (64,32)", mlp_reg_pipe)]:
        pred = model.predict(Xh_test)
        reg_rows.append(
            {
                "model": name,
                "MAE": mean_absolute_error(yh_test, pred),
                "RMSE": root_mean_squared_error(yh_test, pred),
            }
        )
    print(pd.DataFrame(reg_rows).round(1).to_string(index=False))
    print("На табличной регрессии с 1400 строками Ridge/бустинг обычно не хуже MLP и намного")
    print("проще. MLPRegressor чувствителен к масштабу X и y (здесь y ~ 10^4, поэтому")
    print("сеть может сходиться хуже без стандартизации целевой переменной).")

    # =====================================================================
    # 5. ШПАРГАЛКА ПО НЕЙРОСЕТЯМ
    # =====================================================================
    section("Шпаргалка: нейросети и Deep Learning")
    print(
        """
  MLP (sklearn)     - полносвязная сеть для табличных/небольших данных; обязательно
                      масштабирование, early_stopping, alpha (L2), подбор ширины/глубины.
  CNN (PyTorch/TF)  - изображения: свёртки, pooling, BatchNorm, dropout, аугментации,
                      transfer learning (ResNet, EfficientNet).
  RNN/LSTM/GRU      - последовательности/временные ряды; сейчас чаще Transformer.
  Transformer/BERT  - NLP: pretrained-модели (ruBERT, mDeBERTa), fine-tuning на своих
                      данных; для табличных задач обычно не нужны.
  Autoencoder       - сжатие, аномалии, генерация признаков.
  GAN / Diffusion   - генерация изображений/данных.

КОГДА DEEP LEARNING ОПРАВДАН:
  - изображения, видео, звук, естественный язык, графы;
  - очень большие данные и сложные нелинейные зависимости;
  - есть GPU/время и возможность экспериментировать;
  - готовые pretrained-модели под задачу.
КОГДА ЛУЧШЕ КЛАССИКА:
  - табличные данные малого/среднего размера: GradientBoosting/HistGB обычно
    сильнее и дешевле;
  - мало данных, нужна интерпретируемость и быстрый запуск;
  - линейные/простые закономерности.

ГИПЕРПАРАМЕТРЫ MLP:
  hidden_layer_sizes - число слоёв/нейронов; больше -> выше ёмкость, риск переобучения.
  activation         - relu (по умолчанию), tanh, logistic.
  solver             - adam (обычно лучший), sgd, lbfgs (для маленьких данных).
  alpha              - L2-регуляризация весов.
  learning_rate_init - шаг обучения; слишком большой -> расходится, маленький -> долго.
  batch_size         - размер мини-батча; early_stopping + n_iter_no_change.
  Для дисбаланса классов в sklearn MLP нет class_weight: используйте oversampling
  train, sample weights в PyTorch или подбор порога.

ТИПИЧНЫЕ ОШИБКИ:
  - не масштабировать признаки;
  - использовать test для early stopping (в sklearn early_stopping использует
    внутренний validation split из train);
  - огромная сеть на 1000 строк;
  - забыть про воспроизводимость (random_state) и фиксацию версий;
  - сравнивать MLP только с LogisticRegression и не сравнить с бустингом.
        """
    )


if __name__ == "__main__":
    main()
