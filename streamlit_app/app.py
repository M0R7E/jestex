# -*- coding: utf-8 -*-
"""Streamlit-дашборд для ML-модели прогноза оттока клиентов.

Демонстрирует типовой сценарий веб-приложения поверх обученной модели:
  - страница «О данных и модели»: метрики датасета, график, описание пайплайна;
  - страница «Получить предсказание»: скачать пример CSV, загрузить свой CSV,
    посмотреть предпросмотр, получить предсказание и скачать результат;
  - валидация входных колонок, обработка пустого/битого файла;
  - модель и препроцессинг лежат в одном Pipeline и загружаются из joblib
    (если артефакта нет, модель обучается автоматически при первом запуске).

Запуск (из папки streamlit_app или из корня проекта):
    streamlit run streamlit_app/app.py
    streamlit run app.py

Зависимости: streamlit, pandas, numpy, scikit-learn, joblib, matplotlib.
"""

from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Импортируем общий препроцессор и загрузчик данных из шпаргалки (02_preprocessing.py)
prep = import_module("02_preprocessing")

MODEL_PATH = ROOT / "artifacts" / "streamlit_churn_model.joblib"
DATA_PATH = ROOT / "data" / "churn.csv"

# Колонки, которые ждёт Pipeline на входе (ID и target модели не нужны)
REQUIRED_COLUMNS = prep.NUMERIC_FEATURES + prep.CATEGORICAL_FEATURES
NUMERIC_INPUTS = prep.NUMERIC_FEATURES
CATEGORICAL_INPUTS = prep.CATEGORICAL_FEATURES


st.set_page_config(
    page_title="ML Dashboard: отток клиентов",
    layout="wide",
)


@st.cache_resource(show_spinner="Загружаем модель...")
def get_model():
    """Загружает сохранённый Pipeline или обучает его при первом запуске."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    X, y = prep.load_churn_clean()
    model = Pipeline(
        [
            ("prep", prep.build_preprocessor()),
            (
                "model",
                LogisticRegression(
                    max_iter=2000, class_weight="balanced", random_state=42
                ),
            ),
        ]
    )
    model.fit(X, y)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return model


@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    """Читает датасет для страницы с информацией о данных."""
    df = pd.read_csv(DATA_PATH)
    return df.drop_duplicates().reset_index(drop=True)


def page_about() -> None:
    st.title("ML-дашборд: прогноз оттока клиентов")
    st.markdown(
        "Учебный пример end-to-end ML-продукта: **данные → препроцессинг → модель → "
        "предсказание → CSV-заключение**. Модель оценивает вероятность оттока клиента "
        "по его профилю и истории обслуживания."
    )

    df = get_dataset()
    model = get_model()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Клиентов в датасете", f"{len(df):,}")
    col2.metric("Доля оттока", f"{df['churn'].mean() * 100:.1f}%")
    col3.metric("Входных признаков", len(REQUIRED_COLUMNS))
    col4.metric("Класс модели", type(model.named_steps["model"]).__name__)

    left, right = st.columns([1.1, 1])

    with left:
        st.subheader("О данных")
        st.markdown(
            """
            - **Задача:** бинарная классификация (`churn`: 1 — клиент ушёл, 0 — остался).
            - **Признаки:** возраст, срок обслуживания, платежи, тип контракта, способ
              оплаты, обращения в поддержку, активность.
            - **Особенности:** пропуски в числовых признаках, категориальные колонки,
              дисбаланс классов (~18% оттока).
            - **Метрики:** ROC-AUC, F1, recall по классу 1 (см. `03_classification.py`).
            """
        )
        churn_by_contract = (
            df.groupby("contract_type")["churn"].mean().mul(100).round(1)
        )
        st.caption("Доля оттока по типу контракта, %")
        st.bar_chart(churn_by_contract)

    with right:
        st.subheader("Как работает модель")
        st.markdown(
            """
            1. Пользователь загружает CSV с клиентами (колонки как в обучающих данных).
            2. Pipeline сам добавляет производные признаки, заполняет пропуски,
               масштабирует числа и кодирует категории (`OneHotEncoder`).
            3. Логистическая регрессия выдаёт вероятность оттока `churn_probability`.
            4. При вероятности >= 0.5 выставляется `churn_prediction = 1`.
            5. Результат можно посмотреть в таблице и скачать в CSV.
            """
        )
        with st.expander("Ожидаемые колонки входного CSV"):
            st.write(REQUIRED_COLUMNS)
            st.caption(
                "Числовые: " + ", ".join(NUMERIC_INPUTS) + "\n\n"
                "Категориальные: " + ", ".join(CATEGORICAL_INPUTS)
            )
        st.info(
            "Порог 0.5 — базовый. В реальной задаче его подбирают по стоимости "
            "ложной тревоги и пропуска (см. 03_classification.py)."
        )

    st.divider()
    st.caption(
        "Артефакт модели: artifacts/streamlit_churn_model.joblib. "
        "Чтобы переобучить модель на новых данных, удалите файл и перезапустите приложение."
    )


def page_predict() -> None:
    st.title("Получить предсказание")
    st.write(
        "Скачайте пример входного файла или загрузите свой CSV с теми же колонками. "
        "Можно оставлять пропуски в числовых и категориальных признаках — Pipeline их обработает."
    )

    # Пример входного файла для кнопки скачивания
    df = get_dataset()
    sample = df[REQUIRED_COLUMNS].head(5).copy()
    sample.insert(0, "customer_id", [f"DEMO-{i}" for i in range(1, len(sample) + 1)])
    st.download_button(
        "Скачать пример входного CSV",
        data=sample.to_csv(index=False).encode("utf-8-sig"),
        file_name="sample_churn_input.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Загрузите CSV с клиентами", type=["csv"])
    if uploaded is None:
        st.info("Файл не загружен. Можно использовать пример выше.")
        return

    try:
        raw = pd.read_csv(uploaded)
    except Exception as exc:  # noqa: BLE001 - показываем пользователю понятную ошибку
        st.error(f"Не удалось прочитать CSV: {exc}")
        return

    if raw.empty:
        st.error("Файл пустой: загрузите хотя бы одну строку с клиентом.")
        return

    missing = [col for col in REQUIRED_COLUMNS if col not in raw.columns]
    if missing:
        st.error("В файле не хватает обязательных колонок: " + ", ".join(missing))
        st.caption("Ожидаемые колонки: " + ", ".join(REQUIRED_COLUMNS))
        return

    st.success(f"Файл загружен: {len(raw)} строк(и), {raw['customer_id'].nunique() if 'customer_id' in raw else len(raw)} клиент(ов).")
    st.caption("Предпросмотр первых 10 строк:")
    st.dataframe(raw.head(10))

    # При загрузке нового файла сбрасываем прошлый результат
    file_id = getattr(uploaded, "file_id", uploaded.name)
    if st.session_state.get("uploaded_file_id") != file_id:
        st.session_state["uploaded_file_id"] = file_id
        st.session_state.pop("prediction_result", None)

    if st.button("Сформировать предсказание", type="primary"):
        model = get_model()
        try:
            proba = model.predict_proba(raw[REQUIRED_COLUMNS])[:, 1]
        except Exception as exc:  # noqa: BLE001
            st.error(f"Ошибка при предсказании: {exc}")
            return

        result = raw.copy()
        result["churn_probability"] = proba.round(4)
        result["churn_prediction"] = (proba >= 0.5).astype(int)
        st.session_state["prediction_result"] = result

    if "prediction_result" in st.session_state:
        result = st.session_state["prediction_result"]
        st.subheader("Заключение по загруженному файлу")

        m1, m2, m3 = st.columns(3)
        m1.metric("Всего строк", len(result))
        m2.metric("С высоким риском оттока", int(result["churn_prediction"].sum()))
        m3.metric("Средняя вероятность оттока", f"{result['churn_probability'].mean() * 100:.1f}%")

        st.dataframe(result)
        st.download_button(
            "Скачать результат (CSV)",
            data=result.to_csv(index=False).encode("utf-8-sig"),
            file_name="prediction.csv",
            mime="text/csv",
            type="primary",
        )
        st.caption(
            "В файле сохранены исходные колонки + churn_probability и churn_prediction. "
            "Целевая колонка churn, если она была в файле, моделью не используется."
        )


def main() -> None:
    st.sidebar.title("Навигация")
    page = st.sidebar.radio(
        "Раздел",
        ["О данных и модели", "Получить предсказание"],
    )
    st.sidebar.divider()
    st.sidebar.caption(
        "Демо-приложение к шпаргалке по ML. Модель: LogisticRegression в Pipeline "
        "с препроцессингом из 02_preprocessing.py."
    )
    if page == "О данных и модели":
        page_about()
    else:
        page_predict()


if __name__ == "__main__":
    main()
