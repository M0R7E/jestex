# -*- coding: utf-8 -*-
"""01. Разведочный анализ данных (EDA).

Цель EDA - ПОНЯТЬ данные до моделирования:
  1. Размер, типы признаков, качество данных (пропуски, дубликаты, выбросы).
  2. Распределение целевой переменной и дисбаланс классов.
  3. Связи признаков с целью и между собой (корреляции, групповые статистики).
  4. Какие признаки требуют преобразований и какие модели уместны.

Типичные вопросы задания:
  - "Проведите исследовательский анализ данных"
  - "Опишите данные, найдите пропуски/выбросы/закономерности"
  - "Обоснуйте выбор метрик и признаков"

Запуск: python 01_eda.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import load_csv, savefig, section


def main() -> None:
    # =====================================================================
    # 1. ЗАГРУЗКА И ПЕРВИЧНЫЙ ОСМОТР
    # =====================================================================
    section("1. Первичный осмотр датасета churn")
    df = load_csv("churn.csv")
    print(f"Размер: {df.shape[0]} строк x {df.shape[1]} столбцов")
    print(f"Память: {df.memory_usage(deep=True).sum() / 1024:.1f} КБ")
    print("\nПервые 5 строк:")
    print(df.head().to_string())
    print("\nТипы признаков:")
    print(df.dtypes.to_string())
    print("\nУникальные значения (кардинальность):")
    print(df.nunique().sort_values().to_string())

    # =====================================================================
    # 2. КАЧЕСТВО ДАННЫХ: ПРОПУСКИ И ДУБЛИКАТЫ
    # =====================================================================
    section("2. Пропуски, дубликаты, константы")
    missing = pd.DataFrame(
        {
            "пропусков": df.isna().sum(),
            "доля_%": (df.isna().mean() * 100).round(2),
        }
    )
    print("Пропуски:")
    print(missing[missing["пропусков"] > 0].to_string())

    n_dup = df.duplicated().sum()
    print(f"\nПолных дубликатов: {n_dup} ({n_dup / len(df) * 100:.2f}%)")
    print("Дубликаты удаляем ДО train/test split, иначе один и тот же клиент")
    print("может оказаться и в train, и в test -> утечка данных и завышенные метрики.")

    const_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    print(f"Константные признаки: {const_cols or 'нет'}")
    print("customer_id - идентификатор: в модель не идёт, только для анализа/join.")

    # =====================================================================
    # 3. ЦЕЛЕВАЯ ПЕРЕМЕННАЯ
    # =====================================================================
    section("3. Целевая переменная churn")
    counts = df["churn"].value_counts().sort_index()
    shares = df["churn"].value_counts(normalize=True).sort_index() * 100
    target_stats = pd.DataFrame({"count": counts, "share_%": shares.round(2)})
    print(target_stats.to_string())
    minority = shares.min()
    print(f"\nДоля меньшинства: {minority:.2f}%")
    if minority < 20:
        print("Вывод: выраженный дисбаланс классов.")
        print("Что делать: стратифицированный split, class_weight/порог, метрики")
        print("F1/PR-AUC/Recall, а НЕ accuracy (95% 'не ушёл' даёт 95% accuracy).")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Остался (0)", "Ушёл (1)"], counts.values, color=["#4c78a8", "#e45756"])
    for i, v in enumerate(counts.values):
        ax.text(i, v + len(df) * 0.01, f"{v} ({shares.iloc[i]:.1f}%)", ha="center")
    ax.set_title("Распределение оттока клиентов")
    ax.set_ylabel("Количество клиентов")
    savefig(fig, "eda_churn_distribution.png")

    # =====================================================================
    # 4. ЧИСЛОВЫЕ ПРИЗНАКИ: ОПИСАТЕЛЬНЫЕ СТАТИСТИКИ, АСИММЕТРИЯ, ВЫБРОСЫ
    # =====================================================================
    section("4. Числовые признаки")
    num_cols = df.select_dtypes(include="number").columns.drop("churn").tolist()
    desc = df[num_cols].describe().T
    desc["skew"] = df[num_cols].skew()
    desc["missing_%"] = df[num_cols].isna().mean() * 100
    print(desc.round(2).to_string())

    # Правило 1.5*IQR: выбросы по каждому числовому признаку
    outlier_rows = []
    for col in num_cols:
        s = df[col].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = ((s < low) | (s > high)).sum()
        outlier_rows.append((col, round(low, 2), round(high, 2), int(n_out)))
    outliers = pd.DataFrame(outlier_rows, columns=["признак", "нижняя_граница", "верхняя_граница", "выбросов"])
    print("\nВыбросы по правилу 1.5*IQR:")
    print(outliers.to_string(index=False))
    print("\nВажно: выброс != ошибка. Сначала понять природу (опечатка? редкий")
    print("клиент? мошенничество?), потом решать: удалять, клиппировать или оставить.")
    print("Деревья устойчивы к выбросам, линейные модели и KNN - чувствительны.")

    # =====================================================================
    # 5. КАТЕГОРИАЛЬНЫЕ ПРИЗНАКИ И СВЯЗЬ С ЦЕЛЬЮ
    # =====================================================================
    section("5. Категориальные признаки: связь с оттоком")
    cat_cols = ["contract_type", "payment_method"]
    for col in cat_cols:
        tab = (
            df.groupby(col, dropna=False)["churn"]
            .agg(["count", "mean"])
            .rename(columns={"count": "клиентов", "mean": "доля_оттока"})
            .sort_values("доля_оттока", ascending=False)
        )
        tab["доля_оттока"] = (tab["доля_оттока"] * 100).round(1)
        print(f"\n{col}:")
        print(tab.to_string())
    print("\nВывод: тип контракта сильно связан с оттоком (месячные контракты")
    print("уходят заметно чаще). Это кандидат в важные признаки.")

    # Числовые признаки: средние по классам + корреляция с целью
    section("6. Связь числовых признаков с оттоком")
    by_target = df.groupby("churn")[num_cols].mean().T
    by_target.columns = ["среднее_0", "среднее_1"]
    by_target["разница"] = by_target["среднее_1"] - by_target["среднее_0"]
    print("Средние значения по классам:")
    print(by_target.round(2).to_string())

    corr_with_target = (
        df[num_cols + ["churn"]].corr()["churn"].drop("churn").sort_values(key=np.abs, ascending=False)
    )
    print("\nКорреляция Пирсона с churn (по модулю):")
    print(corr_with_target.round(3).to_string())
    print("\nКорреляция показывает ЛИНЕЙНУЮ связь и не равна важности признака.")
    print("Для нелинейных связей смотрите groupby, графики, взаимную информацию,")
    print("важность признаков модели (permutation importance).")

    # Тепловая карта корреляций
    corr = df[num_cols + ["churn"]].corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.index)), corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="Коэффициент корреляции")
    ax.set_title("Корреляции числовых признаков (churn)")
    ax.grid(False)
    savefig(fig, "eda_correlation_heatmap.png")

    # =====================================================================
    # 7. ВТОРОЙ ДАТАСЕТ: РЕГРЕССИЯ (ЦЕНА КВАРТИРЫ)
    # =====================================================================
    section("7. EDA регрессионного датасета housing")
    house = load_csv("housing.csv")
    print(f"Размер: {house.shape}; пропусков по столбцам:")
    print(house.isna().sum()[house.isna().sum() > 0].to_string())
    print("\nКатегориальные признаки:")
    for col in ["district", "renovation"]:
        print(f"  {col}: {house[col].value_counts(dropna=False).to_dict()}")

    print("\nОписание целевой переменной price_thousand:")
    print(house["price_thousand"].describe().round(1).to_string())
    price_skew = house["price_thousand"].skew()
    print(f"Асимметрия цены: {price_skew:.2f}")
    if abs(price_skew) > 0.5:
        print("Цена скошена вправо. Для линейных моделей можно попробовать log1p(price),")
        print("но тогда метрики нужно считать в исходных рублях после expm1.")
    else:
        print("Распределение цены близко к симметричному, log-преобразование не обязательно.")

    num_house = house.select_dtypes(include="number").columns.drop("price_thousand")
    corr_price = house[list(num_house) + ["price_thousand"]].corr()["price_thousand"].drop("price_thousand")
    print("\nКорреляция признаков с ценой:")
    print(corr_price.sort_values(key=np.abs, ascending=False).round(3).to_string())

    # Проверка выбросов по площади
    s = house["area"].dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    high = q3 + 1.5 * iqr
    print(f"\nВыбросов по area > {high:.1f}: {(s > high).sum()} шт.")
    print("Это искусственные экстремальные значения площади - их стоит клиппировать")
    print("или обрабатывать робастно (см. 02_preprocessing.py).")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(house["price_thousand"], bins=35, color="#4c78a8", edgecolor="white")
    axes[0].set_title("Распределение цены квартиры")
    axes[0].set_xlabel("Цена, тыс. руб.")
    axes[0].set_ylabel("Частота")
    axes[1].scatter(house["area"], house["price_thousand"], s=12, alpha=0.5, color="#f58518")
    axes[1].set_title("Площадь vs цена")
    axes[1].set_xlabel("Площадь, м2")
    axes[1].set_ylabel("Цена, тыс. руб.")
    savefig(fig, "eda_housing_price.png")

    # =====================================================================
    # 8. ИТОГОВЫЙ ЧЕК-ЛИСТ EDA
    # =====================================================================
    section("Чек-лист EDA (что сказать в отчёте)")
    print(
        """
1. Размер и структура: строки/столбцы, типы, идентификаторы, кардинальность.
2. Качество: пропуски (сколько и где), дубликаты, константы, выбросы.
3. Цель: баланс классов / распределение / асимметрия, выбор метрик.
4. Признаки: распределения, связь с целью, корреляции, категории.
5. Утечки: нет ли признаков, которые стали известны ПОСЛЕ события (например,
   total_charges после ухода клиента или ID, кодирующий целевую).
6. Решения: что удалить, чем заполнить пропуски, какие преобразования нужны,
   какие модели и метрики адекватны задаче.
        """
    )


if __name__ == "__main__":
    main()
