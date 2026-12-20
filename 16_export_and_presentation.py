# -*- coding: utf-8 -*-
"""16. Упаковка результатов ML-проекта: словарь данных, метаданные, отчёт, ZIP, PPTX.

В реальных проектах и учебных работах недостаточно обучить модель: нужно аккуратно
передать результаты. Этот скрипт показывает типовой «отчётный пакет»:

  artifacts/report_package/
    best_model.joblib          - обученный Pipeline (препроцессинг + модель)
    processed_train.csv        - обработанные признаки train + target
    processed_test.csv         - обработанные признаки test + target
    data_dictionary.csv        - описание колонок: тип, роль, расшифровка
    descriptive_statistics.csv - описательные статистики и доля пропусков
    schema.json                - машиночитаемая схема датасета и модели
    model_metadata.json        - имя модели, признаки, классы, метрики на test
    report.md                  - готовый текстовый отчёт с выводами
    figures/                   - графики из reports/figures + сводка метрик
    presentation.pptx          - презентация (если установлен python-pptx)
  artifacts/report_package.zip - всё содержимое пакета одним архивом

Запуск: python 16_export_and_presentation.py
"""

from __future__ import annotations

import json
import platform
import shutil
import zipfile
from importlib import import_module
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.pipeline import Pipeline

from common import ARTIFACTS_DIR, FIGURES_DIR, ROOT, ensure_dirs, load_csv, savefig, section

grouped = import_module("14_grouped_data")

PACKAGE_DIR = ARTIFACTS_DIR / "report_package"
ZIP_PATH = ARTIFACTS_DIR / "report_package.zip"

COLUMN_DESCRIPTIONS = {
    "device_id": ("string", "идентификатор / группа", "Идентификатор устройства (все строки одной группы держим вместе)"),
    "vibration_x": ("float", "признак", "Вибрация по оси X, условные единицы"),
    "vibration_y": ("float", "признак", "Вибрация по оси Y, условные единицы"),
    "temperature": ("float", "признак", "Температура узла, градусы"),
    "pressure": ("float", "признак", "Давление в контуре, условные единицы"),
    "current": ("float", "признак", "Потребляемый ток, амперы"),
    "operating_mode": ("string", "категориальный признак", "Режим работы: idle / standard / intensive"),
    "state": ("string", "целевая переменная", "Техническое состояние: normal / warning / fault"),
}

FIGURE_FILES = [
    "grouped_model_comparison.png",
    "dependencies_feature_feature.png",
    "dependencies_feature_target.png",
    "multiclass_roc_ovr.png",
    "multiclass_confusion_matrix.png",
]


def build_data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        dtype, role, description = COLUMN_DESCRIPTIONS.get(
            col, (str(df[col].dtype), "признак", "Описание не задано")
        )
        rows.append(
            {
                "column": col,
                "dtype": dtype,
                "role": role,
                "description": description,
                "missing_count": int(df[col].isna().sum()),
                "missing_share_%": round(float(df[col].isna().mean() * 100), 2),
                "n_unique": int(df[col].nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows)


def build_descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    numeric = df.select_dtypes(include="number")
    stats = numeric.describe().T
    stats["skew"] = numeric.skew()
    stats["missing_share_%"] = (numeric.isna().mean() * 100).round(2)
    return stats.round(3).reset_index().rename(columns={"index": "column"})


def add_title(slide, text: str, top: float = 0.35, size: int = 28):
    from pptx.util import Inches, Pt

    box = slide.shapes.add_textbox(Inches(0.55), Inches(top), Inches(12.2), Inches(0.8))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(size)
    p.font.bold = True
    return box


def add_bullets(slide, bullets: list[str], left: float, top: float, width: float, height: float, size: int = 15):
    from pptx.util import Inches, Pt

    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, text in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"• {text}"
        p.font.size = Pt(size)
        p.space_after = Pt(6)
    return box


def add_picture_fit(slide, image_path: Path, left: float, top: float, max_width: float, max_height: float):
    """Вставляет картинку с сохранением пропорций в рамку max_width x max_height (дюймы)."""
    from PIL import Image
    from pptx.util import Inches

    with Image.open(image_path) as img:
        w_px, h_px = img.size
    ratio = min(max_width / w_px, max_height / h_px)
    width_in = w_px * ratio
    height_in = h_px * ratio
    slide.shapes.add_picture(
        str(image_path),
        left=Inches(left),
        top=Inches(top),
        width=Inches(width_in),
        height=Inches(height_in),
    )


def build_presentation(metrics: dict, n_rows: int, n_groups: int, n_train_groups: int,
                       n_test_groups: int, figures_dir: Path, out_path: Path) -> bool:
    """Создаёт презентацию из 6 слайдов. Если python-pptx не установлен - пропускает."""
    try:
        from pptx import Presentation
        from pptx.util import Inches, Pt
    except ImportError:
        print("[пропуск] python-pptx не установлен: pip install python-pptx")
        return False

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Слайд 1: титульный
    slide = prs.slides.add_slide(blank)
    add_title(slide, "ML-проект: прогноз технического состояния оборудования", top=2.2, size=34)
    add_bullets(
        slide,
        [
            "Данные телеметрии устройств, 3 класса состояния",
            "Групповое разбиение, препроцессинг в Pipeline, анализ зависимостей",
            "Сравнение моделей, метрики на отложенных устройствах, Streamlit-приложение",
        ],
        left=1.0, top=3.4, width=11.3, height=2.2, size=18,
    )

    # Слайд 2: данные и разбиение
    slide = prs.slides.add_slide(blank)
    add_title(slide, "Данные и разбиение")
    add_bullets(
        slide,
        [
            f"Всего строк: {n_rows}, устройств (групп): {n_groups}",
            "Целевая переменная: state (normal / warning / fault)",
            f"Train: {n_train_groups} устройств, test: {n_test_groups} устройств",
            "Группы train и test не пересекаются (StratifiedGroupKFold)",
            "Пропуски заполняются медианой своей группы с откатом на глобальную",
            "Винзоризация 0.5%/99.5%, OHE(drop='first'), StandardScaler",
        ],
        left=0.7, top=1.4, width=11.9, height=5.3, size=17,
    )

    # Слайд 3: зависимости
    slide = prs.slides.add_slide(blank)
    add_title(slide, "Анализ зависимостей")
    add_bullets(
        slide,
        [
            "Признак–признак: Пирсон, Спирмен, взаимная информация",
            "Признак–цель: ANOVA F, mutual_info_classif, RandomForest importance",
            "Сводный рейтинг по среднему рангу трёх методов",
            "Сильнейшие признаки: температура, ток, давление",
        ],
        left=0.6, top=1.4, width=4.8, height=5.4, size=15,
    )
    fig = figures_dir / "dependencies_feature_target.png"
    if fig.exists():
        add_picture_fit(slide, fig, left=5.6, top=1.35, max_width=7.3, max_height=5.5)

    # Слайд 4: модель и метрики
    slide = prs.slides.add_slide(blank)
    add_title(slide, "Модель и метрики на test")
    add_bullets(
        slide,
        [
            "Лучшая модель: HistGradientBoostingClassifier в Pipeline",
            f"Accuracy: {metrics['accuracy']:.3f}",
            f"Balanced accuracy: {metrics['balanced_accuracy']:.3f}",
            f"F1 weighted: {metrics['f1_weighted']:.3f}",
            f"F1 macro: {metrics['f1_macro']:.3f}",
            "Сохранение: joblib (весь Pipeline), метаданные в JSON",
        ],
        left=0.6, top=1.4, width=4.8, height=5.4, size=16,
    )
    fig = figures_dir / "metrics_summary.png"
    if fig.exists():
        add_picture_fit(slide, fig, left=5.6, top=1.5, max_width=7.2, max_height=5.2)

    # Слайд 5: приложение
    slide = prs.slides.add_slide(blank)
    add_title(slide, "Streamlit-приложение")
    add_bullets(
        slide,
        [
            "Страница 1: информация о данных, метриках и механизме работы модели",
            "Страница 2: загрузка CSV, предпросмотр, кнопка «Сформировать предсказание»",
            "Результат: таблица с вероятностью и классом + скачивание CSV",
            "Валидация входных колонок и понятные сообщения об ошибках",
            "Запуск: streamlit run streamlit_app/app.py",
            "Сюда вставьте скриншоты работающего приложения (см. streamlit_app/README.md)",
        ],
        left=0.8, top=1.5, width=11.7, height=5.2, size=18,
    )

    # Слайд 6: выводы и артефакты
    slide = prs.slides.add_slide(blank)
    add_title(slide, "Выводы и артефакты")
    add_bullets(
        slide,
        [
            "Данные подготовлены без утечки: split по группам, fit преобразований только на train",
            "Зависимости подтверждены тремя независимыми методами",
            "Модель обучена, проверена на новых устройствах и сохранена в joblib",
            "Отчётный пакет: CSV, JSON, report.md, figures/, presentation.pptx, ZIP-архив",
        ],
        left=0.8, top=1.5, width=11.7, height=4.8, size=18,
    )

    prs.save(out_path)
    return True


def zip_directory(source_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(source_dir.rglob("*")):
            if path.is_file():
                arcname = path.relative_to(source_dir)
                zf.write(path, arcname)


def main() -> None:
    ensure_dirs()
    if PACKAGE_DIR.exists():
        shutil.rmtree(PACKAGE_DIR)
    PACKAGE_DIR.mkdir(parents=True, exist_ok=True)
    (PACKAGE_DIR / "figures").mkdir(exist_ok=True)

    # =====================================================================
    # 1. ДАННЫЕ, МОДЕЛЬ, МЕТРИКИ
    # =====================================================================
    section("1. Обучение итоговой модели и сбор метаданных")
    df = load_csv("telemetry.csv")
    train_df, test_df = grouped.split_by_groups(df)
    X_train_raw, y_train, groups_train = grouped.load_category(train_df)
    X_test_raw, y_test, groups_test = grouped.load_category(test_df)

    model = Pipeline(
        [
            ("prep", grouped.build_preprocessor()),
            (
                "clf",
                HistGradientBoostingClassifier(
                    learning_rate=0.05,
                    max_iter=200,
                    max_leaf_nodes=15,
                    l2_regularization=1.0,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(X_train_raw, y_train)
    pred = model.predict(X_test_raw)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_test, pred)), 4),
        "f1_weighted": round(float(f1_score(y_test, pred, average="weighted")), 4),
        "f1_macro": round(float(f1_score(y_test, pred, average="macro")), 4),
    }
    print("Метрики на test:", metrics)
    print(f"Группы: train={len(groups_train)}, test={len(groups_test)}, "
          f"пересечение={len(set(groups_train) & set(groups_test))}")

    # =====================================================================
    # 2. ТАБЛИЦЫ, СХЕМА, МЕТАДАННЫЕ, МОДЕЛЬ
    # =====================================================================
    section("2. Словарь данных, статистики, схема, модель")
    dictionary = build_data_dictionary(df)
    dictionary.to_csv(PACKAGE_DIR / "data_dictionary.csv", index=False, encoding="utf-8-sig")
    stats = build_descriptive_statistics(df)
    stats.to_csv(PACKAGE_DIR / "descriptive_statistics.csv", index=False, encoding="utf-8-sig")

    prep_fitted = model.named_steps["prep"]
    feature_names = list(prep_fitted.get_feature_names_out())
    train_processed = pd.DataFrame(
        prep_fitted.transform(X_train_raw), columns=feature_names
    )
    train_processed["target"] = y_train.to_numpy()
    test_processed = pd.DataFrame(
        prep_fitted.transform(X_test_raw), columns=feature_names
    )
    test_processed["target"] = y_test.to_numpy()
    train_processed.to_csv(PACKAGE_DIR / "processed_train.csv", index=False, encoding="utf-8-sig")
    test_processed.to_csv(PACKAGE_DIR / "processed_test.csv", index=False, encoding="utf-8-sig")
    joblib.dump(model, PACKAGE_DIR / "best_model.joblib")

    schema = {
        "dataset": "telemetry.csv",
        "n_rows": int(len(df)),
        "n_groups": int(df[grouped.GROUP_COL].nunique()),
        "group_column": grouped.GROUP_COL,
        "target": grouped.TARGET,
        "target_classes": sorted(df[grouped.TARGET].unique().tolist()),
        "input_features": grouped.NUMERIC + grouped.CATEGORICAL,
        "transformed_features": feature_names,
        "split": {
            "strategy": "StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42), первый фолд",
            "train_groups": int(len(groups_train)),
            "test_groups": int(len(groups_test)),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "group_overlap": 0,
        },
        "columns": dictionary[["column", "dtype", "role", "description"]].to_dict(orient="records"),
    }
    (PACKAGE_DIR / "schema.json").write_text(
        json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    model_metadata = {
        "model_name": "HistGradientBoostingClassifier",
        "pipeline_steps": ["GroupMedianImputer", "QuantileWinsorizer", "ColumnTransformer", "HistGradientBoostingClassifier"],
        "hyperparameters": {
            "learning_rate": 0.05,
            "max_iter": 200,
            "max_leaf_nodes": 15,
            "l2_regularization": 1.0,
            "class_weight": "balanced",
        },
        "features": feature_names,
        "classes": list(model.named_steps["clf"].classes_),
        "metrics_test": metrics,
        "artifact": "best_model.joblib",
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    (PACKAGE_DIR / "model_metadata.json").write_text(
        json.dumps(model_metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Сохранены: data_dictionary.csv, descriptive_statistics.csv, "
          "processed_train.csv, processed_test.csv, best_model.joblib, schema.json, model_metadata.json")

    # =====================================================================
    # 3. ГРАФИКИ И ТЕКСТОВЫЙ ОТЧЁТ
    # =====================================================================
    section("3. Графики и report.md")
    figures_pkg = PACKAGE_DIR / "figures"
    copied = []
    for name in FIGURE_FILES:
        src = FIGURES_DIR / name
        if src.exists():
            shutil.copy2(src, figures_pkg / name)
            copied.append(name)
    print(f"Скопировано графиков из reports/figures: {len(copied)} -> {copied or 'нет (запустите 14 и 15)'}")

    # Сводный график метрик (создаём всегда, даже если 14/15 не запускались)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(list(metrics.keys()), list(metrics.values()), color=["#4c78a8", "#54a24b", "#f58518", "#e45756"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Значение")
    ax.set_title("Метрики итоговой модели на test")
    for i, (k, v) in enumerate(metrics.items()):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center")
    savefig(fig, "report_metrics_summary.png")
    shutil.copy2(FIGURES_DIR / "report_metrics_summary.png", figures_pkg / "metrics_summary.png")

    report_lines = [
        "# Отчёт по ML-проекту: прогноз технического состояния оборудования",
        "",
        "## 1. Цель и данные",
        f"Данные телеметрии устройств: {len(df)} строк, {df[grouped.GROUP_COL].nunique()} устройств. "
        f"Целевая переменная `{grouped.TARGET}` имеет классы: {', '.join(schema['target_classes'])}.",
        "В данных есть пропуски в числовых и категориальном признаках и редкие экстремальные пики.",
        "",
        "## 2. Разбиение на выборки",
        f"Использовано групповое разбиение `StratifiedGroupKFold` по `{grouped.GROUP_COL}`: "
        f"train — {len(groups_train)} устройств ({len(train_df)} строк), test — {len(groups_test)} устройств ({len(test_df)} строк). "
        "Пересечения групп нет, доли классов близки. Это исключает утечку информации об устройстве.",
        "",
        "## 3. Предобработка",
        "- `GroupMedianImputer`: пропуски заполняются медианой/модой своей группы, затем глобальной статистикой train.",
        "- `QuantileWinsorizer`: клиппирование 0.5%/99.5% (границы только по train).",
        "- `StandardScaler` для числовых признаков, `OneHotEncoder(drop='first', handle_unknown='ignore')` для категорий.",
        "- Всё объединено в `Pipeline`; fit выполняется только на train, transform — на test и новых данных.",
        "",
        "## 4. Зависимости признаков",
        "Признак–признак: корреляция Пирсона, ранговая корреляция Спирмена, взаимная информация.",
        "Признак–цель: ANOVA F-test, mutual_info_classif, важность признаков RandomForest и сводный рейтинг.",
        "Подробности и графики — в `figures/dependencies_feature_feature.png` и `figures/dependencies_feature_target.png` "
        "(см. также `15_dependencies_and_multiclass.py`).",
        "",
        "## 5. Модель и метрики на test",
        "Итоговая модель: `HistGradientBoostingClassifier` в Pipeline с препроцессингом.",
        "",
        "| Метрика | Значение |",
        "|---|---:|",
        f"| Accuracy | {metrics['accuracy']:.3f} |",
        f"| Balanced accuracy | {metrics['balanced_accuracy']:.3f} |",
        f"| F1 weighted | {metrics['f1_weighted']:.3f} |",
        f"| F1 macro | {metrics['f1_macro']:.3f} |",
        "",
        "## 6. Выводы",
        "- Подготовка данных выполнена без утечки: split по группам, параметры преобразований оценены на train.",
        "- Зависимости подтверждены несколькими независимыми методами; важнейшие признаки — температура, ток, давление.",
        "- Модель показала высокое качество на новых устройствах и сохранена вместе с препроцессингом.",
        "- Для пользователя подготовлено Streamlit-приложение (`streamlit_app/`), принимающее CSV и возвращающее CSV с прогнозом.",
        "",
        "## 7. Содержимое пакета",
        "- `best_model.joblib` — Pipeline (препроцессинг + модель).",
        "- `processed_train.csv`, `processed_test.csv` — обработанные признаки и target.",
        "- `data_dictionary.csv`, `descriptive_statistics.csv` — описание колонок и статистики.",
        "- `schema.json`, `model_metadata.json` — схема данных и метаданные модели.",
        "- `figures/` — графики, `presentation.pptx` — презентация (если установлен python-pptx).",
    ]
    (PACKAGE_DIR / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print("Сохранён report.md")

    # =====================================================================
    # 4. ПРЕЗЕНТАЦИЯ
    # =====================================================================
    section("4. Презентация presentation.pptx")
    pptx_path = PACKAGE_DIR / "presentation.pptx"
    ok = build_presentation(
        metrics, len(df), int(df[grouped.GROUP_COL].nunique()),
        len(groups_train), len(groups_test), figures_pkg, pptx_path,
    )
    if ok:
        print(f"Презентация сохранена: {pptx_path} (6 слайдов)")

    # =====================================================================
    # 5. ZIP-АРХИВ
    # =====================================================================
    section("5. Упаковка в ZIP")
    zip_directory(PACKAGE_DIR, ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH) as zf:
        names = zf.namelist()
    print(f"Архив: {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1024:.1f} КБ), файлов: {len(names)}")
    for name in names:
        print(f"  {name}")

    # =====================================================================
    # 6. ШПАРГАЛКА
    # =====================================================================
    section("Шпаргалка: что положить в отчёт и презентацию")
    print(
        """
  ОТЧЁТ (report.md / README / notebook):
    1. Цель, предметная область, целевая переменная и метрика.
    2. Данные: объём, признаки, пропуски, выбросы, дисбаланс.
    3. Разбиение: почему такое (случайное / стратифицированное / групповое / временное).
    4. Предобработка: что и почему, где fit только на train.
    5. Анализ зависимостей: методы, результаты, интерпретация.
    6. Модели и тюнинг: какие модели, какие гиперпараметры, CV.
    7. Метрики на test: таблица, графики, разбор ошибок.
    8. Приложение/внедрение: как пользоваться, формат входа/выхода.
    9. Выводы и ограничения; список файлов архива.

  ПРЕЗЕНТАЦИЯ (4-6 слайдов):
    1. Титул: тема, данные, модель.
    2. Данные и разбиение.
    3. Зависимости/EDA (график).
    4. Модель и метрики (таблица/график).
    5. Приложение: скриншоты страниц и результата (CSV).
    6. Выводы и артефакты.

  АРХИВ ПРОЕКТА:
    модель (.joblib), препроцессор, метаданные (.json), обработанные CSV,
    графики, отчёт, презентация, requirements.txt, README с командами запуска.

  ТИПИЧНЫЕ ОШИБКИ:
    - в отчёте нет обоснования split и метрик;
    - word-отчёт без графиков и таблиц;
    - модель сохранена без препроцессора/версий библиотек;
    - архив не открывается или содержит устаревшие артефакты;
    - в презентации нет скриншотов реально работающего приложения.
        """
    )


if __name__ == "__main__":
    main()
