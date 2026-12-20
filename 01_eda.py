# -*- coding: utf-8 -*-
"""01. Разведочный анализ данных (EDA).

Цель EDA - ПОНЯТЬ данные до моделирования:
  1. Размер, типы признаков, качество данных (пропуски, дубликаты, выбросы).
  2. Практическое удаление дубликатов и строк с null (с обоснованием, когда это можно).
  3. Анализ доли пропусков по колонкам и связи пропуска с целевой переменной.
  4. Распределение целевой переменной и дисбаланс классов.
  5. Связи признаков с целью и между собой (корреляции, групповые статистики).
  6. Какие признаки требуют преобразований и какие модели уместны.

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
    # 2. КАЧЕСТВО ДАННЫХ: ДУБЛИКАТЫ, ПРОПУСКИ, КОНСТАНТЫ
    # =====================================================================
    section("2. Качество данных: дубликаты, пропуски, константы")

    # --- 2.1. Дубликаты: находим и удаляем ДО split ----------------------
    n_dup = int(df.duplicated().sum())
    print(f"Полных дубликатов: {n_dup} ({n_dup / len(df) * 100:.2f}%)")
    if n_dup > 0:
        print("Примеры дублирующихся строк:")
        print(df[df.duplicated(keep=False)].sort_values(list(df.columns)).head(4).to_string())
    print("\nУдаляем полные дубликаты ДО train/test split: иначе один и тот же")
    print("объект попадёт и в train, и в test -> утечка данных и завышенные метрики.")
    rows_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"df.drop_duplicates(): {rows_before} -> {len(df)} строк (удалено {rows_before - len(df)})")
    print(f"Проверка после очистки: df.duplicated().sum() = {df.duplicated().sum()}")

    dup_by_id = int(df.duplicated(subset=["customer_id"], keep=False).sum())
    print(f"\nСтрок с повторяющимся customer_id (бизнес-ключ): {dup_by_id}")
    print("Полные копии строк удаляем, а разные записи одного клиента за разные")
    print("даты/сессии - НЕТ: это разные наблюдения. Для них нужен групповой или")
    print("временной split, а не drop_duplicates (см. 14_grouped_data.py).")
    print("Проверить частичные дубликаты: df.duplicated(subset=['customer_id'], keep=False).")

    # --- 2.2. Пропуски: сколько и где ------------------------------------
    missing = pd.DataFrame(
        {
            "пропусков": df.isna().sum(),
            "доля_%": (df.isna().mean() * 100).round(2),
        }
    )
    print("\nПропуски по колонкам (после удаления дубликатов):")
    print(missing[missing["пропусков"] > 0].to_string())
    missing_cols = missing[missing["пропусков"] > 0].index.tolist()

    rows_any_na = int(df.isna().any(axis=1).sum())
    print(f"\nСтрок хотя бы с одним пропуском: {rows_any_na} ({rows_any_na / len(df) * 100:.2f}%)")
    rows_all_na = int(df.isna().all(axis=1).sum())
    print(f"Полностью пустых строк: {rows_all_na}")

    # Столбчатая диаграмма доли пропусков по колонкам
    miss_share = (df.isna().mean() * 100).sort_values(ascending=False)
    miss_share = miss_share[miss_share > 0]
    if len(miss_share):
        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.barh(miss_share.index[::-1], miss_share.values[::-1], color="#f58518", alpha=0.9)
        ax.set_xlabel("Доля пропусков, %")
        ax.set_title("Пропуски по колонкам (churn)")
        for i, value in enumerate(miss_share.values[::-1]):
            ax.text(value + 0.05, i, f"{value:.2f}%", va="center", fontsize=9)
        savefig(fig, "eda_missing_values.png")

    # --- 2.3. Удаление строк с null: показываем последствия на копии ----
    print("\nУдаление строк с пропусками (демонстрация на копиях DataFrame):")
    df_dropna_all = df.dropna()
    lost = len(df) - len(df_dropna_all)
    print(f"  df.dropna(): {len(df)} -> {len(df_dropna_all)} строк "
          f"(потеря {lost}, {lost / len(df) * 100:.2f}%)")
    print(f"    доля churn=1 до: {df['churn'].mean() * 100:.2f}%, "
          f"после dropna(): {df_dropna_all['churn'].mean() * 100:.2f}%")
    for col in missing_cols:
        n_na = int(df[col].isna().sum())
        print(f"  df.dropna(subset=['{col}']): удалит {n_na} строк ({n_na / len(df) * 100:.2f}%)")
    threshold = len(df.columns) - 1
    df_thresh = df.dropna(thresh=threshold)
    print(f"  df.dropna(thresh={threshold}): оставить строки, где не больше 1 пропуска -> "
          f"{len(df_thresh)} строк (удалено {len(df) - len(df_thresh)})")
    print(f"  Пропусков в целевой переменной churn: {int(df['churn'].isna().sum())} "
          f"-> строки с пустой целью удаляем ВСЕГДА (df.dropna(subset=['churn'])).")

    print("\nКогда удалять строки с null:")
    print("  + цель пропущена -> удалить строку (или восстановить цель из источника);")
    print("  + пропусков мало (<1-5%) и они случайны (MCAR) -> удалить можно, если данных достаточно;")
    print("  + случайные дубликаты/явный мусор -> удалить до split;")
    print("  - пропусков много (5-20%+) или они неслучайны (MAR/MNAR) -> НЕ удалять строки,")
    print("    а импутировать и добавить индикатор пропуска;")
    print("  - в test/продакшене строки с null не удаляем: Pipeline должен их обработать.")
    print(f"\nВ этом датасете dropna() теряет {lost / len(df) * 100:.1f}% строк и меняет баланс классов,")
    print("поэтому в 02_preprocessing.py пропуски заполняются медианой/модой + missing indicator,")
    print("а все строки сохраняются.")

    # --- 2.4. Связан ли сам факт пропуска с целевой переменной? ----------
    print("\nПроверка информативности пропуска (доля churn=1 при пропуске и без):")
    for col in missing_cols:
        is_na = df[col].isna()
        if is_na.any() and (~is_na).any():
            rate_na = df.loc[is_na, "churn"].mean() * 100
            rate_ok = df.loc[~is_na, "churn"].mean() * 100
            print(f"  {col:18s}: пропуск -> {rate_na:5.1f}%, есть значение -> {rate_ok:5.1f}%")
    print("Если разница заметная, пропуск информативен (MAR/MNAR): сохраняйте индикатор")
    print("(SimpleImputer(add_indicator=True)) вместо удаления строк.")

    # --- 2.5. Ориентиры по доле пропусков --------------------------------
    print("\nОриентиры по доле пропусков (эвристика, не догма):")
    print("  0%        - ничего делать не нужно;")
    print("  <1-5%     - удалить строки (если MCAR) ИЛИ импутировать; цель -> всегда удалять;")
    print("  5-20%     - импутация (медиана/мода, KNN/Iterative) + индикатор пропуска;")
    print("  20-40%    - импутация по группе/модели + индикатор, проверить связь с целью;")
    print("  >40-60%   - рассмотреть удаление признака, если он не критичен для бизнеса;")
    print("  >80-90%   - почти всегда удалить колонку или оставить только флаг пропуска;")
    print("  цель      - строки с пропущенной целью удаляем всегда (не импутируем target).")

    const_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    print(f"\nКонстантные признаки: {const_cols or 'нет'}")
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
    n_house_dup = int(house.duplicated().sum())
    print(f"Исходный размер: {house.shape}; полных дубликатов: {n_house_dup}")
    house = house.drop_duplicates().reset_index(drop=True)
    print(f"После drop_duplicates(): {house.shape}")
    house_na_rows = int(house.isna().any(axis=1).sum())
    print(f"Строк с пропусками: {house_na_rows} ({house_na_rows / len(house) * 100:.2f}%)")
    print("Удалять такие строки не будем: пропусков мало (<5%), но они затрагивают")
    print("категориальные и числовой признаки; в 04_regression.py они заполняются")
    print("внутри Pipeline (медиана/мода), чтобы не терять данные и не ловить утечку.")
    print("\nПропусков по столбцам:")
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
