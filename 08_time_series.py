# -*- coding: utf-8 -*-
"""08. Временные ряды и прогнозирование.

Главные отличия от обычной табличной задачи:
  1. Порядок строк ВАЖЕН. Нельзя перемешивать данные и делать случайный split.
  2. Нельзя использовать будущее для предсказания прошлого (data leakage):
     лаги и скользящие окна считаются ТОЛЬКО по прошлым значениям (shift!).
  3. Train всегда раньше test; CV - TimeSeriesSplit (расширяющееся окно).
  4. Всегда нужны наивные базовые линии: naive, seasonal naive, moving average.
  5. Признаки делятся на:
       - лаги/скользящие статистики целевой переменной;
       - календарные (день недели, праздники, синус/косинус сезона);
       - экзогенные, известные на момент прогноза (план промо, погода и т.д.).
     Если экзогенный признак неизвестен в будущем (например, фактический трафик),
     его тоже нужно лагировать или строить прогноз.

Что демонстрируется:
  - EDA ряда: тренд, недельная и годовая сезонность, автокорреляции.
  - Временной split (последние 90 дней - test).
  - Лаговые, rolling и календарные признаки.
  - Baseline: naive, seasonal naive, moving average.
  - Ridge, RandomForest, HistGradientBoosting + TimeSeriesSplit CV.
  - Одношаговый и рекурсивный многошаговый прогноз, сравнение метрик.

Запуск: python 08_time_series.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import RANDOM_STATE, ensure_dirs, load_csv, savefig, section

LAGS = [1, 7, 14, 28, 365]
WINDOWS = [7, 28]
HORIZON = 90
FEATURES = (
    [f"lag_{lag}" for lag in LAGS]
    + [f"roll_mean_{w}" for w in WINDOWS]
    + [f"roll_std_{w}" for w in WINDOWS]
    + ["dow_sin", "dow_cos", "doy_sin", "doy_cos", "is_weekend", "promo"]
)


def calendar_features(dates: pd.Series) -> pd.DataFrame:
    """Календарные признаки, известные заранее для любой будущей даты."""
    dt = pd.to_datetime(dates)
    dow = dt.dt.day_of_week
    doy = dt.dt.day_of_year
    return pd.DataFrame(
        {
            "dow_sin": np.sin(2 * np.pi * dow / 7.0),
            "dow_cos": np.cos(2 * np.pi * dow / 7.0),
            "doy_sin": np.sin(2 * np.pi * doy / 365.25),
            "doy_cos": np.cos(2 * np.pi * doy / 365.25),
            "is_weekend": (dow >= 5).astype(int).to_numpy(),
        },
        index=dates.index,
    )


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Лаги и rolling считаются со сдвигом shift(1) - только прошлое!

    Пример утечки: rolling_mean_7 без shift(1) включает сегодняшнюю продажу,
    то есть модель "подсматривает" ответ. Поэтому сначала shift(1), потом rolling.
    """
    out = df.copy().sort_values("date").reset_index(drop=True)
    sales = out["sales"]
    for lag in LAGS:
        out[f"lag_{lag}"] = sales.shift(lag)
    past = sales.shift(1)
    for w in WINDOWS:
        out[f"roll_mean_{w}"] = past.rolling(w).mean()
        out[f"roll_std_{w}"] = past.rolling(w).std()
    cal = calendar_features(out["date"])
    for col in cal.columns:
        out[col] = cal[col]
    return out


def recursive_forecast(model, history: list[float], future: pd.DataFrame) -> np.ndarray:
    """Многошаговый прогноз: будущие лаги = предыдущие ПРЕДСКАЗАНИЯ модели.

    history - фактические продажи до начала прогноза (в хронологическом порядке).
    future  - DataFrame с колонками date и promo (план промо известен заранее).
    """
    hist = list(history)
    preds = []
    for _, row in future.iterrows():
        feats = {}
        for lag in LAGS:
            feats[f"lag_{lag}"] = hist[-lag]
        for w in WINDOWS:
            window_vals = hist[-w:]
            feats[f"roll_mean_{w}"] = float(np.mean(window_vals))
            feats[f"roll_std_{w}"] = float(np.std(window_vals, ddof=1))
        cal = calendar_features(pd.Series([pd.Timestamp(row["date"])]))
        for col in ["dow_sin", "dow_cos", "doy_sin", "doy_cos", "is_weekend"]:
            feats[col] = float(cal[col].iloc[0])
        feats["promo"] = float(row["promo"])
        X_row = pd.DataFrame([feats])[FEATURES]
        pred = float(model.predict(X_row)[0])
        preds.append(pred)
        hist.append(pred)
    return np.array(preds)


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    smape = np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred) + 1e-9)) * 100
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "MAPE_%": mape, "sMAPE_%": smape}


def main() -> None:
    ensure_dirs()
    df = load_csv("sales.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    print(f"Ряд: {len(df)} дней, с {df['date'].min().date()} по {df['date'].max().date()}")

    # =====================================================================
    # 1. EDA ВРЕМЕННОГО РЯДА
    # =====================================================================
    section("1. EDA: тренд, сезонность, автокорреляции")
    print(df.describe().round(1).to_string())
    print("\nАвтокорреляции продаж (лаг -> корреляция):")
    for lag in [1, 2, 7, 14, 30, 90, 365]:
        print(f"  lag={lag:3d}: {df['sales'].autocorr(lag=lag):.3f}")
    print("Сильная корреляция на лаге 7 = недельная сезонность; лаг 365 = годовая.")
    monthly = df.set_index("date")["sales"].resample("ME").mean()
    print("\nСредние продажи по месяцам (последние 12 месяцев):")
    print(monthly.tail(12).round(1).to_string())

    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    axes[0].plot(df["date"], df["sales"], color="#4c78a8", linewidth=0.8, alpha=0.8, label="продажи")
    axes[0].plot(df["date"], df["sales"].rolling(28).mean(), color="#e45756", linewidth=1.8, label="скользящее среднее 28 дней")
    axes[0].set_title("Продажи: тренд и сезонность")
    axes[0].set_ylabel("Продажи")
    axes[0].legend()
    axes[1].plot(monthly.index, monthly.values, marker="o", markersize=3, color="#54a24b")
    axes[1].set_title("Средние продажи по месяцам")
    axes[1].set_ylabel("Средние продажи")
    savefig(fig, "time_series_eda.png")

    # =====================================================================
    # 2. ПРИЗНАКИ И ВРЕМЕННОЙ SPLIT
    # =====================================================================
    section("2. Лаги, rolling-признаки и временной split")
    feat = build_features(df).dropna().reset_index(drop=True)
    print(f"После dropna из-за лага 365 осталось строк: {len(feat)}")
    print("Признаки:", ", ".join(FEATURES))
    print("target = sales текущего дня; лаги и rolling используют только прошлое (shift(1)).")

    train = feat.iloc[:-HORIZON].reset_index(drop=True)
    test = feat.iloc[-HORIZON:].reset_index(drop=True)
    print(f"train: {train['date'].min().date()} .. {train['date'].max().date()} ({len(train)} дней)")
    print(f"test : {test['date'].min().date()} .. {test['date'].max().date()} ({len(test)} дней)")
    print("Тест - последние 90 дней (будущее), обучение - всё, что раньше. Перемешивать нельзя!")

    X_train, y_train = train[FEATURES], train["sales"]
    X_test, y_test = test[FEATURES], test["sales"]

    # =====================================================================
    # 3. БАЗОВЫЕ ЛИНИИ (NAIVE BASELINES)
    # =====================================================================
    section("3. Наивные базовые линии на test")
    s = df.set_index("date")["sales"]
    test_dates = test["date"]
    naive_pred = s.shift(1).loc[test_dates].to_numpy()
    seasonal_naive_pred = s.shift(7).loc[test_dates].to_numpy()
    ma7_pred = s.shift(1).rolling(7).mean().loc[test_dates].to_numpy()
    baselines = {
        "Naive (вчера)": naive_pred,
        "Seasonal naive (7 дней назад)": seasonal_naive_pred,
        "Moving average 7": ma7_pred,
    }
    baseline_rows = []
    for name, pred in baselines.items():
        m = regression_metrics(y_test, pred)
        m["model"] = name
        baseline_rows.append(m)
    print(pd.DataFrame(baseline_rows).set_index("model").round(2).to_string())
    print("\nЛюбая ML-модель должна быть лучше naive/seasonal naive, иначе она не нужна.")

    # =====================================================================
    # 4. МОДЕЛИ И TimeSeriesSplit CV
    # =====================================================================
    section("4. Сравнение моделей (TimeSeriesSplit на train)")
    models = {
        "Ridge (alpha=5)": Pipeline(
            [("scaler", StandardScaler()), ("model", Ridge(alpha=5.0))]
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=400, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        ),
    }
    tscv = TimeSeriesSplit(n_splits=5)
    scoring = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"}
    rows = []
    for name, model in models.items():
        res = cross_validate(model, X_train, y_train, cv=tscv, scoring=scoring, n_jobs=-1)
        rows.append(
            {
                "model": name,
                "MAE_cv": -res["test_mae"].mean(),
                "RMSE_cv": -res["test_rmse"].mean(),
                "fit_time": res["fit_time"].mean(),
            }
        )
    cv_table = pd.DataFrame(rows).sort_values("RMSE_cv")
    print(cv_table.round(2).to_string(index=False))
    print("\nTimeSeriesSplit: каждый следующий фолд валидирует на более позднем отрезке,")
    print("обучение идёт только на прошлом. Обычный KFold здесь даёт утечку будущего.")

    best_name = cv_table.iloc[0]["model"]
    print(f"\nЛучшая модель по CV RMSE: {best_name}")
    best_model = models[best_name].fit(X_train, y_train)
    one_step_pred = best_model.predict(X_test)

    # =====================================================================
    # 5. ОЦЕНКА НА TEST: ОДНОШАГОВЫЙ И РЕКУРСИВНЫЙ ПРОГНОЗ
    # =====================================================================
    section("5. Итоговые метрики на test (90 дней)")
    history_before_test = df.loc[df["date"] < test["date"].min(), "sales"].astype(float).tolist()
    recursive_pred = recursive_forecast(
        best_model, history_before_test, test[["date", "promo"]]
    )

    test_rows = []
    for name, pred in baselines.items():
        m = regression_metrics(y_test, pred)
        m["model"] = name
        test_rows.append(m)
    for name, pred in [
        (f"{best_name} (1 шаг, фактические лаги)", one_step_pred),
        (f"{best_name} (рекурсивно 90 дней)", recursive_pred),
    ]:
        m = regression_metrics(y_test, pred)
        m["model"] = name
        test_rows.append(m)
    test_table = pd.DataFrame(test_rows).set_index("model")[
        ["MAE", "RMSE", "MAPE_%", "sMAPE_%"]
    ].sort_values("RMSE")
    print(test_table.round(2).to_string())
    print("\nОдношаговый прогноз использует реальные продажи вчера/неделю назад (лаги).")
    print("Рекурсивный 90-дневный использует собственные предсказания как лаги:")
    print("ошибки накапливаются, а деревья не умеют экстраполировать тренд -> хуже.")
    print("Для длинного горизонта лучше: прямое обучение на горизонт h, детрендинг/")
    print("дифференцирование, или модель с явным линейным трендом (Ridge/ARIMA).")

    # График прогноза на test
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.plot(test["date"], y_test, color="black", linewidth=2.0, label="Факт")
    ax.plot(test["date"], seasonal_naive_pred, color="#9e9e9e", linestyle="--", label="Seasonal naive (t-7)")
    ax.plot(test["date"], one_step_pred, color="#4c78a8", linewidth=1.8, label=f"{best_name}, 1 шаг")
    ax.plot(test["date"], recursive_pred, color="#e45756", linewidth=1.8, label=f"{best_name}, рекурсивно")
    ax.set_title("Прогноз продаж на последние 90 дней")
    ax.set_ylabel("Продажи")
    ax.legend(fontsize=9)
    savefig(fig, "time_series_forecast.png")

    # Остатки одношаговой модели
    residuals = np.asarray(y_test) - one_step_pred
    print(f"\nОстатки одношаговой модели: mean={residuals.mean():.2f}, std={residuals.std():.2f}")
    print("Проверьте остатки на автокорреляцию и сезонность: если структура осталась,")
    print("модель не уловила часть закономерности.")

    # =====================================================================
    # 6. ШПАРГАЛКА
    # =====================================================================
    section("Шпаргалка по временным рядам")
    print(
        """
ПОРЯДОК РАБОТЫ:
  1. Построить график, разложить на тренд/сезонность/шум, проверить стационарность
     (ADF/KPSS в statsmodels), посмотреть ACF/PACF.
  2. Сделать временной split (последние 10-30% или несколько фолдов TimeSeriesSplit).
  3. Построить naive / seasonal naive / moving average baseline.
  4. Создать лаги (1,7,14,...), rolling mean/std (ТОЛЬКО по shift(1)!) и календарь.
  5. Обучить модели, сравнить по MAE/RMSE/MAPE/sMAPE; выбрать по CV.
  6. Проверить остатки, интервалы прогноза, дрейф и качество на горизонте.

МОДЕЛИ:
  Naive / Seasonal naive - обязательный baseline (особенно для сезонных рядов).
  Exponential Smoothing / Holt-Winters / ETS - сглаживание + тренд + сезонность.
  ARIMA / SARIMA / SARIMAX - классика для одного ряда, авторегрессия + разности + MA.
  Prophet - тренд/сезонности/праздники, устойчив к пропускам, удобен для бизнеса.
  Ridge/ElasticNet на лагах - быстрый интерпретируемый ML-baseline, хорошо экстраполирует
      линейный тренд, если добавить признаки тренда/времени.
  RandomForest / GradientBoosting на лагах - сильны при многих рядах и экзогенных
      признаках, но НЕ экстраполируют тренд за пределы train.
  LSTM / GRU / Transformer / N-BEATS - большие данные, длинные зависимости,
      несколько рядов; требуют аккуратной валидации и много ресурсов.

МЕТРИКИ:
  MAE - средняя абсолютная ошибка (в единицах ряда), устойчива к выбросам.
  RMSE - сильнее штрафует большие ошибки.
  MAPE - средняя относительная ошибка, %, ломается при нулях/малых значениях.
  sMAPE - симметричная MAPE, мягче к малым значениям.
  MASE - ошибка относительно naive-прогноза (удобно сравнивать ряды).
  Всегда сравнивайте метрики с baseline и смотрите на бизнес-смысл ошибки.

ТИПИЧНЫЕ ОШИБКИ:
  - случайный split/shuffle по времени;
  - rolling без shift(1) или нормализация по всему ряду;
  - использование будущих экзогенных признаков, неизвестных на момент прогноза;
  - утечка target при построении календарных/праздничных признаков;
  - оценка только одношагового прогноза, когда нужен прогноз на 30/90 дней;
  - отсутствие naive-baseline и вывод "модель хорошая" без сравнения.
        """
    )


if __name__ == "__main__":
    main()
