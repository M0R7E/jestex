# -*- coding: utf-8 -*-
"""09. NLP: классификация текстов.

Задача: по тексту обращения в поддержку определить тему (доставка, оплата,
возврат, качество). Это типичная NLP-задача классификации текста.

Что демонстрируется:
  1. Очистка текста (нижний регистр, ё->е, пунктуация).
  2. TF-IDF: word n-grams (1,2) и char_wb n-grams (3,4); сравнение представлений.
  3. Модели: MultinomialNB, ComplementNB, LogisticRegression, LinearSVC.
  4. Кросс-валидация по macro F1 (классы равноправны), финальная оценка на test.
  5. Confusion matrix, classification_report, топ-признаки классов.
  6. Предсказание новых текстов и сохранение всего Pipeline.

ВАЖНО: vectorizer и модель объединены в Pipeline. Нельзя делать fit_vectorizer
на всех текстах до split - это утечка (словарь и idf подсмотрят test).

Запуск: python 09_nlp.py
"""

from __future__ import annotations

import re
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from common import ARTIFACTS_DIR, RANDOM_STATE, ensure_dirs, load_csv, savefig, section

warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
# В sklearn 1.10 параметр C у LogisticRegression объявлен устаревшим в пользу alpha.
warnings.filterwarnings("ignore", message="'C' was deprecated.*", category=FutureWarning)


def clean_text(text: str) -> str:
    """Простая нормализация русского текста.

    Для русского языка полезно: нижний регистр, ё -> е, убрать пунктуацию/цифры.
    В реальных проектах добавляют лемматизацию (pymorphy3) или стемминг (Snowball),
    но TF-IDF с char n-grams часто хорошо работает и без них.
    """
    text = str(text).lower().replace("ё", "е")
    text = re.sub(r"[^а-яa-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def make_vectorizer(kind: str = "union"):
    """Создаёт новый vectorizer (нужен новый экземпляр для каждого Pipeline)."""
    word = TfidfVectorizer(
        preprocessor=clean_text,
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.9,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w\w+\b",
    )
    char = TfidfVectorizer(
        preprocessor=clean_text,
        analyzer="char_wb",
        ngram_range=(3, 4),
        max_features=6000,
        sublinear_tf=True,
    )
    if kind == "word":
        return word
    if kind == "char":
        return char
    if kind == "union":
        return FeatureUnion([("word", word), ("char", char)])
    raise ValueError(f"Неизвестный kind: {kind}")


def top_features(pipe: Pipeline, top_n: int = 6) -> None:
    """Показывает самые весомые n-граммы для каждого класса линейной модели."""
    vectorizer = pipe.named_steps["vectorizer"]
    model = pipe.named_steps["model"]
    names = np.asarray(vectorizer.get_feature_names_out())
    classes = model.classes_
    if hasattr(model, "coef_"):
        weights = np.asarray(model.coef_)
    elif hasattr(model, "feature_log_prob_"):
        weights = np.asarray(model.feature_log_prob_)
    else:
        print("Модель не поддерживает прямую интерпретацию коэффициентов.")
        return
    print(f"Топ-{top_n} признаков по классам (вес в модели {type(model).__name__}):")
    for i, cls in enumerate(classes):
        top_idx = np.argsort(weights[i])[::-1][:top_n]
        feats = ", ".join(f"{names[j]} ({weights[i, j]:.2f})" for j in top_idx)
        print(f"  {cls:10s}: {feats}")


def main() -> None:
    ensure_dirs()
    df = load_csv("texts.csv")
    print(f"Датасет: {df.shape[0]} текстов, классы: {df['label'].value_counts().to_dict()}")

    # =====================================================================
    # 1. SPLIT И ОЧИСТКА
    # =====================================================================
    section("1. Train/test split и подготовка текста")
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.25, random_state=RANDOM_STATE, stratify=df["label"]
    )
    print(f"train={len(X_train_text)}, test={len(X_test_text)}")
    print("Примеры до/после очистки:")
    for text in df["text"].head(3):
        print(f"  ДО : {text}")
        print(f"  ПОСЛЕ: {clean_text(text)}")
    print("\nПочему нужна очистка: пунктуация и регистр создают дубли признаков,")
    print("ё/е в русском пишут по-разному. Но не переусердствуйте: иногда знаки")
    print("препинания и цифры несут смысл (например, 'не пришёл' vs 'пришёл').")

    # =====================================================================
    # 2. СРАВНЕНИЕ ПРЕДСТАВЛЕНИЙ ТЕКСТА
    # =====================================================================
    section("2. TF-IDF: слово vs символьные n-граммы vs объединение")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rep_rows = []
    for kind in ["word", "char", "union"]:
        pipe = Pipeline(
            [
                ("vectorizer", make_vectorizer(kind)),
                (
                    "model",
                    LogisticRegression(C=5.0, class_weight="balanced", max_iter=3000, random_state=RANDOM_STATE),
                ),
            ]
        )
        res = cross_validate(pipe, X_train_text, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
        pipe.fit(X_train_text, y_train)
        n_features = len(pipe.named_steps["vectorizer"].get_feature_names_out())
        rep_rows.append(
            {
                "представление": kind,
                "features": n_features,
                "f1_macro_cv": res["test_score"].mean(),
                "std": res["test_score"].std(),
                "fit_time": res["fit_time"].mean(),
            }
        )
    rep_table = pd.DataFrame(rep_rows).sort_values("f1_macro_cv", ascending=False)
    print(rep_table.round(3).to_string(index=False))
    print("\nWord TF-IDF ловит отдельные слова и словосочетания; char_wb n-grams")
    print("устойчивы к опечаткам и окончаниям (важно для русского языка).")
    print("Объединение обычно даёт лучшее качество, но больше признаков.")
    best_kind = rep_table.iloc[0]["представление"]
    print(f"Выбрано представление по CV: {best_kind}")

    # =====================================================================
    # 3. СРАВНЕНИЕ МОДЕЛЕЙ КЛАССИФИКАЦИИ ТЕКСТА
    # =====================================================================
    section("3. Сравнение моделей (5-fold CV, macro F1)")
    models = {
        "MultinomialNB": MultinomialNB(alpha=0.5),
        "ComplementNB": ComplementNB(alpha=0.5),
        "LogisticRegression": LogisticRegression(
            C=5.0, class_weight="balanced", max_iter=3000, random_state=RANDOM_STATE
        ),
        "LinearSVC": LinearSVC(C=0.5, class_weight="balanced", random_state=RANDOM_STATE),
    }
    rows = []
    for name, model in models.items():
        pipe = Pipeline([("vectorizer", make_vectorizer(best_kind)), ("model", model)])
        res = cross_validate(pipe, X_train_text, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
        rows.append(
            {
                "model": name,
                "f1_macro_cv": res["test_score"].mean(),
                "std": res["test_score"].std(),
                "fit_time": res["fit_time"].mean(),
            }
        )
    model_table = pd.DataFrame(rows).sort_values("f1_macro_cv", ascending=False)
    print(model_table.round(3).to_string(index=False))
    print("\nПочему macro F1: классы равны по размеру, но macro F1 одинаково важен")
    print("для каждого класса; accuracy здесь тоже информативна, но macro F1 строже.")

    best_model_name = model_table.iloc[0]["model"]
    print(f"\nЛучшая модель по CV: {best_model_name}")
    best_pipe = Pipeline(
        [("vectorizer", make_vectorizer(best_kind)), ("model", models[best_model_name])]
    )
    best_pipe.fit(X_train_text, y_train)
    y_pred = best_pipe.predict(X_test_text)

    # =====================================================================
    # 4. ФИНАЛЬНАЯ ОЦЕНКА НА TEST
    # =====================================================================
    section("4. Оценка на test")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
    print(f"F1 macro: {f1_score(y_test, y_pred, average='macro'):.3f}")
    print(f"F1 weighted: {f1_score(y_test, y_pred, average='weighted'):.3f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, digits=3))

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Матрица ошибок ({best_model_name}, {best_kind})")
    savefig(fig, "nlp_confusion_matrix.png")

    # =====================================================================
    # 5. ИНТЕРПРЕТАЦИЯ И НОВЫЕ ПРИМЕРЫ
    # =====================================================================
    section("5. Какие слова/символы важны для классов")
    top_features(best_pipe)

    print("\nПредсказания для новых текстов (не из train/test):")
    new_texts = [
        "Курьер не привёз заказ вовремя, где посылка",
        "С карты дважды списали деньги, оплата не проходит",
        "Хочу вернуть бракованный товар и получить деньги",
        "Товар сломался в первый день, не работает кнопка",
        "Почему заказ задерживается на складе уже неделю",
    ]
    preds = best_pipe.predict(new_texts)
    if hasattr(best_pipe, "predict_proba"):
        proba = best_pipe.predict_proba(new_texts)
        for text, pred, probs in zip(new_texts, preds, proba):
            print(f"  [{pred}] p={probs.max():.2f} | {text}")
    elif hasattr(best_pipe, "decision_function"):
        scores = best_pipe.decision_function(new_texts)
        for text, pred, score in zip(new_texts, preds, scores):
            print(f"  [{pred}] margin={score.max():.2f} | {text}")
    else:
        for text, pred in zip(new_texts, preds):
            print(f"  [{pred}] | {text}")
    print("\nНа новых данных важно следить за уверенностью и обрабатывать")
    print("неуверенные случаи (низкий margin/вероятность) через ручную проверку.")

    # =====================================================================
    # 6. СОХРАНЕНИЕ ПАЙПЛАЙНА
    # =====================================================================
    section("6. Сохранение модели")
    path = ARTIFACTS_DIR / "nlp_pipeline.joblib"
    joblib.dump(best_pipe, path)
    print(f"Сохранено: {path}")
    print("Сохраняем vectorizer + model вместе: на вход подаётся сырой текст.")

    # =====================================================================
    # 7. ШПАРГАЛКА ПО NLP
    # =====================================================================
    section("Шпаргалка: NLP-классификация текстов")
    print(
        """
  MultinomialNB / ComplementNB - очень быстрый baseline для текстов (мешок слов
        + TF-IDF), хорошо работает при малом числе данных и многих классах.
  LogisticRegression           - сильный интерпретируемый линейный baseline;
        хорошо с TF-IDF, поддерживает class_weight и вероятности.
  LinearSVC / SGDClassifier    - быстрые линейные SVM для больших разреженных
        данных; LinearSVC не даёт вероятностей (нужна калибровка/decision_function).
  Деревья/бустинг на TF-IDF    - обычно проигрывают линейным моделям на sparse
        высокой размерности (много признаков, мало объектов).
  FastText / word embeddings   - когда мало данных/нужна семантическая близость.
  BERT / ruBERT / трансформеры - лучшее качество на сложных задачах, если есть
        данные/GPU; требуют токенизации и fine-tuning (HuggingFace).

ЧТО ПОПРОБОВАТЬ В ПЕРВУЮ ОЧЕРЕДЬ:
  1. TF-IDF word (1,2) + LogisticRegression / LinearSVC -> быстрый baseline.
  2. Добавить char_wb (3,5) n-grams -> устойчивость к опечаткам и морфологии.
  3. Попробовать лемматизацию (pymorphy3) и стоп-слова (осторожно с "не").
  4. Подобрать C/alpha, ngram_range, min_df, max_features по CV.
  5. Оценивать macro F1 при дисбалансе, смотреть confusion matrix.

ТИПИЧНЫЕ ОШИБКИ:
  - fit vectorizer на всех текстах до split (утечка);
  - дубликаты текстов и в train, и в test (завышенная метрика);
  - accuracy при дисбалансе классов; для бинарного NLP смотрите PR-AUC/recall;
  - удалять стоп-слова, не проверив, что они не несут смысла;
  - использовать тестовые тексты для подбора гиперпараметров.
        """
    )


if __name__ == "__main__":
    main()
