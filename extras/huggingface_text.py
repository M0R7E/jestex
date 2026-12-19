# -*- coding: utf-8 -*-
"""ОПЦИОНАЛЬНО: трансформеры для текста (HuggingFace).

Требуется: pip install transformers torch (см. requirements-optional.txt).
Запуск: python extras/huggingface_text.py (нужен интернет для загрузки модели).

Здесь показано:
  1. Готовый pipeline для анализа тональности русского текста (zero-shot/inference).
  2. Как в общих чертах выглядит fine-tuning BERT-подобной модели под свои классы.

Когда использовать трансформеры:
  - сложная семантика, контекст, ирония, длинные тексты;
  - есть достаточно размеченных данных (сотни-тысячи примеров на класс);
  - доступны GPU/время; TF-IDF + LogReg/LinearSVC остаётся отличным baseline.

Популярные русскоязычные модели:
  cointegrated/rubert-tiny2, ai-forever/ruBert-base, DeepPavlov/rubert-base-cased,
  blanchefort/rubert-base-cased-sentiment (тональность), mDeBERTa-v3 для мультиязычных.
"""

from __future__ import annotations


def sentiment_demo() -> None:
    from transformers import pipeline

    # Для тональности можно взять готовую модель; для своих 4 тем (доставка/оплата/...)
    # нужен fine-tuning на размеченных обращениях.
    classifier = pipeline(
        "text-classification",
        model="blanchefort/rubert-base-cased-sentiment",
        top_k=1,
    )
    texts = [
        "Спасибо, курьер приехал вовремя, всё отлично!",
        "Ужас, товар сломался в первый же день, деньги верните.",
        "Когда наконец привезут мой заказ?",
    ]
    for text, pred in zip(texts, classifier(texts)):
        print(f"{text}\n  -> {pred}")


# ---------------------------------------------------------------------------
# КАК ДЕЛАТЬ FINE-TUNING ПОД СВОИ КЛАССЫ (псевдокод-шаги, API transformers
# меняется между версиями, поэтому сверяйтесь с документацией своей версии):
#
# from datasets import Dataset
# from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
#                           TrainingArguments, Trainer)
#
# 1) df = pd.read_csv("data/texts.csv"); labels = sorted(df["label"].unique())
#    label2id = {name: i for i, name in enumerate(labels)}
#    id2label = {i: name for name, i in label2id.items()}
# 2) tokenizer = AutoTokenizer.from_pretrained("cointegrated/rubert-tiny2")
#    ds = Dataset.from_pandas(df).map(
#        lambda b: tokenizer(b["text"], truncation=True, padding="max_length", max_length=128),
#        batched=True)
#    ds = ds.map(lambda b: {"label": [label2id[x] for x in b["label"]]}, batched=True)
#    ds = ds.train_test_split(test_size=0.2, seed=42)
# 3) model = AutoModelForSequenceClassification.from_pretrained(
#        "cointegrated/rubert-tiny2", num_labels=len(labels),
#        id2label=id2label, label2id=label2id)
# 4) args = TrainingArguments(
#        output_dir="artifacts/rubert", learning_rate=2e-5,
#        per_device_train_batch_size=8, num_train_epochs=3,
#        eval_strategy="epoch", save_strategy="epoch",
#        load_best_model_at_end=True, metric_for_best_model="f1")
# 5) Trainer(model=model, args=args, train_dataset=ds["train"],
#            eval_dataset=ds["test"], processing_class=tokenizer)  # в новых версиях
#    .train() и .evaluate()
#
# ВАЖНО: split ДО tokenizer/обучения; метрики macro F1; early stopping по validation;
#     для маленьких данных (как 200 текстов) TF-IDF+LogReg из 09_nlp.py часто
#     не хуже и намного дешевле; трансформеры раскрываются на 1000+ примерах.
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    sentiment_demo()
