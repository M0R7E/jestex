# -*- coding: utf-8 -*-
"""Генератор учебных датасетов для шпаргалки.

Все данные синтетические и создаются с фиксированным seed, поэтому результаты
воспроизводимы. В каждом датасете специально заложены «жизненные» проблемы:
пропуски, дубликаты, категориальные признаки, дисбаланс классов, выбросы и т.д.

Что создаётся в data/:
  churn.csv         - бинарная классификация (отток клиентов), есть пропуски и дубли
  housing.csv       - регрессия (цена квартиры), категориальные признаки и пропуски
  customers.csv     - кластеризация (сегментация клиентов), целевой переменной нет
  texts.csv         - NLP-классификация обращений в поддержку (4 класса)
  sales.csv         - временной ряд продаж с трендом, сезонностью и промо
  transactions.csv  - поиск аномалий / мошенничества (есть скрытая разметка)
  items.csv         - товары для рекомендательной системы
  interactions.csv  - оценки пользователей товаров для рекомендательной системы
  digits.csv        - мини-«компьютерное зрение»: изображения цифр 8x8 (sklearn)
  telemetry.csv     - групповые данные: телеметрия устройств (3 класса состояния)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import DATA_DIR, RANDOM_STATE, ensure_dirs, section


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def make_churn(rng: np.random.Generator) -> pd.DataFrame:
    """Отток клиентов. Цель churn: 1 - ушёл, 0 - остался."""
    n = 1500
    age = np.clip(rng.normal(40, 13, n), 18, 75).round()
    tenure = rng.integers(1, 73, n)
    contract = rng.choice(
        ["Месяц-в-месяц", "Год", "Два года"], n, p=[0.55, 0.25, 0.20]
    )
    payment = rng.choice(
        ["Электронный кошелёк", "Банковская карта", "Банковский перевод", "Кредитная карта"],
        n,
        p=[0.25, 0.40, 0.20, 0.15],
    )
    # Месячный платёж зависит от типа контракта
    base = np.where(contract == "Месяц-в-месяц", 78, np.where(contract == "Год", 65, 58))
    monthly_charges = np.clip(rng.normal(base, 20), 20, 160).round()
    support_calls = np.clip(rng.poisson(1.2, n), 0, 8)
    is_active = rng.binomial(1, np.where(tenure > 12, 0.82, 0.65), n)

    # Месячный контракт = выше риск оттока (нет долгосрочной фиксации).
    logit = (
        -2.10
        + 0.95 * (contract == "Месяц-в-месяц")
        + 0.42 * support_calls
        + 0.009 * monthly_charges
        - 0.024 * tenure
        - 0.45 * is_active
        + 0.004 * (age - 40)
    )
    churn = rng.binomial(1, sigmoid(logit))

    df = pd.DataFrame(
        {
            "customer_id": [f"C{i:05d}" for i in range(1, n + 1)],
            "age": age.astype(float),
            "tenure_months": tenure,
            "monthly_charges": monthly_charges,
            "total_charges": (monthly_charges * tenure * rng.normal(1.0, 0.04, n)).round(1),
            "contract_type": contract,
            "payment_method": payment,
            "support_calls": support_calls,
            "is_active": is_active,
            "churn": churn,
        }
    )

    # 12 точных дубликатов - чтобы в EDA было что найти и удалить
    df = pd.concat([df, df.sample(12, random_state=RANDOM_STATE)], ignore_index=True)

    # Пропуски: реалистичные, не в целевой переменной
    for col, frac in [("age", 0.015), ("monthly_charges", 0.008), ("total_charges", 0.035)]:
        idx = rng.choice(df.index, size=int(len(df) * frac), replace=False)
        df.loc[idx, col] = np.nan
    return df


def make_housing(rng: np.random.Generator) -> pd.DataFrame:
    """Регрессия: цена квартиры (в тыс. руб.)."""
    n = 1400
    district = rng.choice(
        ["Центр", "Север", "Юг", "Запад", "Восток"], n, p=[0.18, 0.22, 0.2, 0.2, 0.2]
    )
    renovation = rng.choice(["Без ремонта", "Косметический", "Евро"], n, p=[0.35, 0.45, 0.20])
    area = np.clip(rng.normal(68, 22, n), 28, 180).round(1)
    rooms = np.clip((area / 24 + rng.normal(0, 0.55, n)).round(), 1, 6).astype(int)
    total_floors = rng.integers(5, 26, n)
    floor = np.array([rng.integers(1, tf + 1) for tf in total_floors])
    building_age = rng.integers(0, 55, n)
    distance = np.clip(rng.exponential(7, n) + 1, 1, 35).round(1)

    district_effect = pd.Series(district).map(
        {"Центр": 1300, "Север": 400, "Юг": 150, "Запад": 250, "Восток": -100}
    ).to_numpy()
    reno_effect = pd.Series(renovation).map(
        {"Без ремонта": 0, "Косметический": 550, "Евро": 1400}
    ).to_numpy()

    price = (
        3500
        + 105 * area
        + 500 * rooms
        + 45 * floor
        - 28 * building_age
        - 135 * distance
        + district_effect
        + reno_effect
        + rng.normal(0, 550, n)
    )
    df = pd.DataFrame(
        {
            "area": area,
            "rooms": rooms,
            "floor": floor,
            "total_floors": total_floors,
            "building_age": building_age,
            "distance_to_center": distance,
            "district": district,
            "renovation": renovation,
            "price_thousand": price.round(1),
        }
    )
    # Немного пропусков и 5 «выбросов» по площади
    for col in ["distance_to_center", "district", "renovation"]:
        idx = rng.choice(df.index, size=12, replace=False)
        df.loc[idx, col] = np.nan
    df.loc[rng.choice(df.index, 5, replace=False), "area"] = rng.uniform(250, 320, 5).round(1)
    return df


def make_customers(rng: np.random.Generator) -> pd.DataFrame:
    """Кластеризация: 4 сегмента клиентов, разметки нет."""
    centers = [
        # annual_income (тыс. руб.), spending_score, age, purchases_per_year
        (38, 78, 26, 28),
        (95, 82, 36, 22),
        (85, 22, 46, 7),
        (42, 24, 55, 6),
    ]
    sizes = [230, 210, 220, 240]
    rows = []
    for (income, spend, age, purch), size in zip(centers, sizes):
        rows.append(
            pd.DataFrame(
                {
                    "annual_income": rng.normal(income, 9, size).clip(12, 160),
                    "spending_score": rng.normal(spend, 9, size).clip(1, 100),
                    "age": rng.normal(age, 6, size).clip(18, 75),
                    "purchases_per_year": rng.normal(purch, 4, size).clip(1, 45),
                }
            )
        )
    df = pd.concat(rows, ignore_index=True).sample(frac=1.0, random_state=RANDOM_STATE)
    df.insert(0, "customer_id", [f"U{i:04d}" for i in range(1, len(df) + 1)])
    return df.round(1)


def make_texts() -> pd.DataFrame:
    """NLP: обращения в поддержку, 4 класса."""
    data = {
        "доставка": [
            "Где мой заказ, курьер ещё не приехал",
            "Когда будет доставка заказа",
            "Курьер опаздывает уже второй час",
            "Посылка не пришла в указанный срок",
            "Заказ задерживается на складе",
            "Доставка перенесена на завтра",
            "Курьер не дозвонился и уехал",
            "Не могу отследить трек-номер посылки",
            "Трек-номер не обновляется несколько дней",
            "Посылка застряла в сортировочном центре",
            "Доставили заказ не по адресу",
            "Указал неверный адрес доставки, помогите исправить",
            "Можно ли изменить адрес доставки",
            "Курьер привезёт заказ сегодня вечером",
            "Выберите другой интервал доставки",
            "Отделение доставки закрыто, куда ехать",
            "Посылку вернули отправителю",
            "Курьер оставил пакет у соседей",
            "Заказ до сих пор не передан в службу доставки",
            "Нужно ускорить доставку",
            "Заберите посылку из пункта выдачи",
            "Почему курьер не привёз заказ",
            "Доставка осуществляется в другой город",
            "Как перенести дату доставки",
            "Посылка едет слишком долго",
            "Отслеживание показывает, что заказ в пути",
            "Курьер попросил встретить у подъезда",
            "Доставка на этаж не входит в стоимость",
            "Не привезли часть заказа",
            "Курьер должен был приехать утром",
            "Заказ лежит в пункте выдачи",
            "Продлите хранение посылки в пункте выдачи",
            "Курьерская служба потеряла посылку",
            "Не могу получить заказ по трек-номеру",
            "Укажите точное время доставки",
            "Посылка пришла повреждённой при доставке",
            "Курьер отменил доставку без предупреждения",
            "Доставка в выходной день возможна",
            "Как связаться с курьером",
            "Заказ ещё не собран для доставки",
            "Доставьте заказ по новому адресу",
            "Посылка ожидает вручения",
            "Почему доставка платная",
            "Курьер не нашёл дом",
            "Задерживается выдача заказа в пункте выдачи",
            "Доставка была запланирована на понедельник",
            "Где находится моя посылка сейчас",
            "Курьер приехал раньше времени",
            "Нужно поменять пункт выдачи заказа",
            "Доставка заказа задерживается на два дня",
        ],
        "оплата": [
            "Списали деньги дважды за один заказ",
            "Не проходит оплата банковской картой",
            "Почему списалась лишняя сумма",
            "Не могу оплатить заказ на сайте",
            "Ошибка платежа при оформлении",
            "Банк отклонил транзакцию",
            "Оплата зависла в статусе обработки",
            "Деньги ушли, а заказ не создался",
            "Не пришёл чек об оплате",
            "Изменить способ оплаты в заказе",
            "Можно ли оплатить при получении",
            "Не работает оплата через электронный кошелёк",
            "С карты списались средства без заказа",
            "Как вернуть ошибочное списание",
            "Платёж не отображается в личном кабинете",
            "Не начислились бонусы за оплату",
            "Почему оплата в рассрочку недоступна",
            "Оплата прошла, но статус заказа не изменился",
            "Нужен счёт на оплату для юридического лица",
            "Не могу привязать новую карту",
            "Почему списание произошло после отмены",
            "Оплата картой не принимается",
            "Двойное списание при оплате",
            "Сколько стоит доставка и как оплатить",
            "Не прошёл платёж через СБП",
            "Чек с неверной суммой",
            "Оплата по QR-коду не сработала",
            "Не могу пополнить баланс",
            "Средства заморожены на карте",
            "Почему не применяется промокод при оплате",
            "Как изменить карту для оплаты",
            "Транзакция отклонена банком",
            "Не приходят уведомления об оплате",
            "Оплатил заказ, а он не оплачен",
            "Ошибка при подтверждении платежа",
            "Не могу оплатить подписку",
            "Списание за подписку без согласия",
            "Как получить закрывающие документы об оплате",
            "Оплата не проходит второй раз",
            "Карта не поддерживает онлайн-оплату",
            "Почему сняли деньги за доставку",
            "Нужно выставить счёт",
            "Оплата прошла дважды, верните разницу",
            "Не отображается история платежей",
            "Не работает безналичная оплата",
            "Сумма к оплате не совпадает с корзиной",
            "Почему не проходит платёж с новой карты",
            "Оплата бонусами не срабатывает",
            "Как оплатить заказ частями",
            "Списание денег за отменённый заказ",
        ],
        "возврат": [
            "Хочу вернуть товар обратно в магазин",
            "Как оформить возврат заказа",
            "Товар не подошёл, хочу сдать его",
            "Не подошёл размер, нужен возврат",
            "Прошло больше четырнадцати дней, можно ли вернуть",
            "Оформите возврат бракованного товара",
            "Деньги за возврат до сих пор не пришли",
            "Когда вернутся средства после возврата",
            "Хочу обменять товар на другой размер",
            "Как вернуть товар по гарантии",
            "Заявление на возврат товара",
            "Верните деньги за отменённый заказ",
            "Куда отправить товар для возврата",
            "Не принимают возврат в пункте выдачи",
            "Возврат оформлен, но статус не меняется",
            "Хочу отказаться от товара и получить деньги",
            "Можно ли вернуть распакованный товар",
            "Верните предоплату за заказ",
            "Как получить деньги обратно за некачественный товар",
            "Не пришёл возврат на карту",
            "Хочу сдать товар в течение гарантийного срока",
            "Обмен товара не подошёл по цвету",
            "Возврат части заказа",
            "Товар оказался лишним, оформляю возврат",
            "Как отправить возврат почтой",
            "Отмените заказ и верните оплату",
            "Не могу оформить заявку на возврат",
            "Вернуть товар без чека",
            "Пункт возврата не работает",
            "Сколько ждать возврат денег",
            "Хочу вернуть деньги за подписку",
            "Возврат товара надлежащего качества",
            "Курьер не забрал товар на возврат",
            "Верните деньги за бракованную вещь",
            "Какой срок возврата товара",
            "Не устраивает товар, хочу сдать",
            "Возврат средств после отмены заказа",
            "Хочу поменять товар или вернуть деньги",
            "Заберите товар обратно и верните деньги",
            "Не вернули деньги за возврат",
            "Оформил возврат, но деньги не поступили",
            "Можно вернуть товар другого размера",
            "Возврат комиссии за заказ",
            "Хочу расторгнуть договор и вернуть товар",
            "Куда писать заявление на возврат",
            "Товар не подошёл по фасону, возврат",
            "Верните деньги за неиспользованную услугу",
            "Как вернуть подарочную карту",
            "Заявка на возврат отклонена",
            "Вернуть товар из другого города",
        ],
        "качество": [
            "Товар пришёл сломанным",
            "Не работает после включения",
            "Бракованный товар, требуется замена",
            "Товар не соответствует описанию",
            "Очень плохое качество материалов",
            "На корпусе царапина и скол",
            "В комплекте не хватает деталей",
            "Истёк срок годности",
            "Ткань порвалась после первой стирки",
            "Сломалась кнопка на устройстве",
            "Пришла другая модель товара",
            "Цвет не совпадает с фото",
            "Упаковка была вскрыта",
            "Товар работает с перебоями",
            "Постоянно выключается сам",
            "Не заряжается аккумулятор",
            "Экран поцарапан при распаковке",
            "Запах химии от товара",
            "Шов разошёлся",
            "Молния сломалась сразу",
            "Не хватает комплектующих",
            "Инструкция отсутствует в коробке",
            "Прислали не тот размер",
            "Бракованная партия товара",
            "Устройство перегревается",
            "Качество сборки ужасное",
            "Товар повреждён при транспортировке",
            "Крышка треснула",
            "Не работает динамик",
            "Отклеилась подошва",
            "Появилась ржавчина",
            "Товар оказался подделкой",
            "Не выполняет заявленные функции",
            "Провод переломлен",
            "Крепление сломалось",
            "Некорректно отображается информация",
            "Товар неисправен",
            "Пришёл с дефектом",
            "Скол на стекле",
            "Пятно на одежде",
            "Не работает беспроводная связь",
            "Брак в механизме",
            "Ручка отломилась",
            "Дисплей мерцает",
            "Не держит батарею",
            "Сломался в первый день использования",
            "Пришёл помятым",
            "Не работают кнопки управления",
            "Дефект покрытия",
            "Внешний вид товара испорчен",
        ],
    }
    rows = [(text, label) for label, texts in data.items() for text in texts]
    return pd.DataFrame(rows, columns=["text", "label"])


def make_sales(rng: np.random.Generator) -> pd.DataFrame:
    """Временной ряд: ежедневные продажи за 3 года."""
    dates = pd.date_range("2022-01-01", "2024-12-31", freq="D")
    t = np.arange(len(dates))
    dow = dates.day_of_week.to_numpy()
    day_of_year = dates.day_of_year.to_numpy()
    promo = (rng.random(len(dates)) < 0.13).astype(int)
    # Промо чаще в декабре и по пятницам/субботам
    promo = np.where((dates.month.to_numpy() == 12) & (rng.random(len(dates)) < 0.25), 1, promo)

    trend = 0.065 * t
    yearly = 28 * np.sin(2 * np.pi * (day_of_year - 60) / 365.25)
    weekly = np.where(dow >= 5, 38, np.where(dow == 4, 14, 0))
    new_year = np.where((dates.month == 12) & (dates.day >= 20), 35, 0)
    noise = rng.normal(0, 14, len(dates))
    sales = 180 + trend + yearly + weekly + new_year + 42 * promo + noise
    sales = np.clip(sales, 30, None).round(1)

    return pd.DataFrame({"date": dates, "sales": sales, "promo": promo})


def make_transactions(rng: np.random.Generator) -> pd.DataFrame:
    """Аномалии: обычные операции и мошеннические (для проверки unsupervised)."""
    n_normal, n_fraud = 2800, 70
    # Обычные операции
    amount_n = np.clip(rng.lognormal(7.6, 0.8, n_normal), 100, 30000).round(0)
    hour_n = np.clip(rng.normal(14, 4, n_normal), 0, 23).round().astype(int)
    tx_day_n = rng.poisson(1.6, n_normal) + 1
    foreign_n = rng.binomial(1, 0.04, n_normal)
    online_n = rng.binomial(1, 0.55, n_normal)

    # Мошеннические: крупные суммы, ночь, зарубежные/онлайн, много операций
    amount_f = np.clip(rng.lognormal(10.6, 0.55, n_fraud), 15000, 250000).round(0)
    hour_f = rng.choice([0, 1, 2, 3, 4, 5, 23], n_fraud)
    tx_day_f = rng.poisson(5, n_fraud) + 3
    foreign_f = rng.binomial(1, 0.65, n_fraud)
    online_f = rng.binomial(1, 0.85, n_fraud)

    df = pd.DataFrame(
        {
            "amount": np.concatenate([amount_n, amount_f]),
            "hour": np.concatenate([hour_n, hour_f]),
            "tx_per_day": np.concatenate([tx_day_n, tx_day_f]),
            "is_foreign": np.concatenate([foreign_n, foreign_f]),
            "is_online": np.concatenate([online_n, online_f]),
            "is_fraud": np.concatenate([np.zeros(n_normal, int), np.ones(n_fraud, int)]),
        }
    )
    # Немного «шумных» нормальных операций, похожих на мошенничество
    noisy_idx = rng.choice(n_normal, 25, replace=False)
    df.loc[noisy_idx, "amount"] = rng.uniform(20000, 80000, 25).round(0)
    df.loc[noisy_idx, "is_foreign"] = 1
    df.loc[noisy_idx, "hour"] = rng.choice([1, 2, 3, 23], 25)
    return df.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)


def make_recommender(rng: np.random.Generator):
    """Рекомендации: товары с категориями + разреженные оценки пользователей."""
    categories = ["Электроника", "Одежда", "Книги", "Дом", "Спорт"]
    n_items = 60
    items = pd.DataFrame(
        {
            "item_id": [f"I{i:03d}" for i in range(1, n_items + 1)],
            "category": np.repeat(categories, n_items // len(categories)),
            "price": np.round(rng.uniform(300, 15000, n_items), 0),
            "quality": np.round(rng.uniform(2.5, 5.0, n_items), 2),
        }
    )
    item_ids = items["item_id"].to_numpy()
    item_cat = items["category"].to_numpy()
    item_quality = items["quality"].to_numpy()

    n_users = 240
    interactions = []
    for u in range(n_users):
        uid = f"U{u:03d}"
        # У каждого пользователя 1-2 любимые категории
        fav = set(rng.choice(categories, size=rng.choice([1, 2], p=[0.35, 0.65]), replace=False))
        fav_mask = np.array([c in fav for c in item_cat])
        p_rate = np.where(fav_mask, 0.55, 0.12)
        chosen = rng.random(n_items) < p_rate
        if chosen.sum() < 5:
            chosen = rng.choice(n_items, size=6, replace=False)
        for idx in np.flatnonzero(chosen):
            rating = 3.0 + 1.25 * fav_mask[idx] + 0.45 * (item_quality[idx] - 3.7) + rng.normal(0, 0.55)
            interactions.append((uid, item_ids[idx], int(np.clip(round(rating), 1, 5))))
    inter = pd.DataFrame(interactions, columns=["user_id", "item_id", "rating"])
    return items, inter


def make_digits() -> pd.DataFrame:
    """8x8-изображения цифр из sklearn (мини-аналог CV-задачи)."""
    from sklearn.datasets import load_digits

    bunch = load_digits()
    X = pd.DataFrame(bunch.data.round(3))
    X.columns = [f"pixel_{i}" for i in range(X.shape[1])]
    X.insert(0, "target", bunch.target)
    return X


def make_telemetry(rng: np.random.Generator) -> pd.DataFrame:
    """Групповые данные: телеметрия устройств, 3 класса технического состояния.

    Каждое устройство (device_id) даёт несколько измерений. Устройства имеют
    индивидуальное смещение датчиков, поэтому строки одного device_id нельзя
    разносить в train и test (иначе утечка групповой информации). Есть пропуски,
    категориальный режим работы и немного экстремальных значений для винзоризации.
    """
    n_devices = 36
    per_device = 25
    states = np.array(["normal", "warning", "fault"])
    state_means = {
        0: np.array([0.18, 0.15, 54.0, 2.05, 4.1]),
        1: np.array([0.48, 0.40, 67.0, 2.45, 5.3]),
        2: np.array([0.86, 0.74, 82.0, 2.95, 6.9]),
    }
    mode_probs = {
        0: [0.30, 0.60, 0.10],
        1: [0.10, 0.50, 0.40],
        2: [0.05, 0.25, 0.70],
    }
    rows = []
    for d in range(1, n_devices + 1):
        device_id = f"DEV-{d:02d}"
        offset = rng.normal(0, 0.35, 5)
        # У каждого устройства свой профиль состояний, но все классы встречаются
        probs = rng.dirichlet([3.0, 1.6, 0.9])
        chosen_states = rng.choice(3, size=per_device, p=probs)
        # Гарантируем хотя бы по одному наблюдению каждого класса на устройстве:
        # так демонстрация групповой стратификации стабильнее на маленькой выборке.
        chosen_states[:3] = [0, 1, 2]
        rng.shuffle(chosen_states)
        for state_idx in chosen_states:
            base = state_means[int(state_idx)] + offset
            noise = rng.normal(0, [0.12, 0.12, 4.5, 0.16, 0.35])
            vals = base + noise
            mode = rng.choice(["idle", "standard", "intensive"], p=mode_probs[int(state_idx)])
            rows.append(
                {
                    "device_id": device_id,
                    "vibration_x": vals[0],
                    "vibration_y": vals[1],
                    "temperature": vals[2],
                    "pressure": vals[3],
                    "current": vals[4],
                    "operating_mode": mode,
                    "state": states[int(state_idx)],
                }
            )
    df = pd.DataFrame(rows)

    # Пропуски в числовых и категориальных признаках
    for col, frac in [
        ("vibration_x", 0.04),
        ("vibration_y", 0.03),
        ("temperature", 0.035),
        ("pressure", 0.03),
        ("current", 0.04),
        ("operating_mode", 0.03),
    ]:
        idx = rng.choice(len(df), size=int(len(df) * frac), replace=False)
        df.loc[idx, col] = np.nan

    # Пара экстремальных значений (реальные редкие пики, не ошибки)
    normal_idx = np.flatnonzero(df["state"].to_numpy() == "normal")
    out_idx = rng.choice(normal_idx, size=4, replace=False)
    df.loc[out_idx, "vibration_x"] = rng.uniform(2.5, 4.0, size=4)

    for col in ["vibration_x", "vibration_y", "temperature", "pressure", "current"]:
        df[col] = df[col].astype(float).round(3)
    return df.sample(frac=1.0, random_state=RANDOM_STATE + 7).reset_index(drop=True)


def main() -> None:
    ensure_dirs()
    rng = np.random.default_rng(RANDOM_STATE)

    datasets = {
        "churn.csv": make_churn(rng),
        "housing.csv": make_housing(rng),
        "customers.csv": make_customers(rng),
        "texts.csv": make_texts(),
        "sales.csv": make_sales(rng),
        "transactions.csv": make_transactions(rng),
        "digits.csv": make_digits(),
    }
    items, interactions = make_recommender(rng)
    datasets["items.csv"] = items
    datasets["interactions.csv"] = interactions
    # Отдельный rng, чтобы добавление датасета не меняло уже сгенерированные файлы
    datasets["telemetry.csv"] = make_telemetry(np.random.default_rng(2025))

    section("Генерация учебных датасетов")
    for name, df in datasets.items():
        path = DATA_DIR / name
        df.to_csv(path, index=False, encoding="utf-8")
        print(f"{name:20s} shape={df.shape}  ->  {path.relative_to(DATA_DIR.parent)}")
    print("\nГотово. Теперь можно запускать 01_eda.py и остальные скрипты.")


if __name__ == "__main__":
    main()
