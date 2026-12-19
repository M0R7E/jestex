# Шпаргалка по машинному обучению на Python

Учебный проект-шпаргалка: **14 самостоятельных скриптов** с разбором полного цикла
работы с данными — от EDA и предобработки до обучения, сравнения моделей,
интерпретации и сохранения в продакшен. Всё на русском, с примерами, пояснениями
прямо в коде и синтетическими датасетами, чтобы каждый файл можно было запустить
без скачивания внешних данных.

> Данные синтетические (seed=42): цифры в выводе нужны для демонстрации подхода,
> а не как эталон качества. Все скрипты проверены и запускаются одной командой.

---

## Быстрый старт

```bash
# 1. (желательно) виртуальное окружение
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 2. зависимости
pip install -r requirements.txt

# 3. сгенерировать учебные датасеты в data/ (они уже лежат в репозитории)
python 00_generate_data.py

# 4. запускать любой скрипт по отдельности
python 01_eda.py
python 03_classification.py

# или все сразу (проверка, что всё работает)
python run_all.py
# быстрее, если data/ уже есть:
python run_all.py --skip-generate
```

Требования: Python 3.10+ (проверено на 3.13), `numpy`, `pandas`, `scipy`,
`scikit-learn`, `matplotlib`, `joblib`. Точные протестированные версии — в
`requirements.txt`. После запуска графики складываются в `reports/figures/`,
модели — в `artifacts/`.

---

## Карта файлов

| Файл | Тема | Датасет | Что внутри |
|---|---|---|---|
| `00_generate_data.py` | Генерация данных | — | 9 синтетических датасетов с пропусками, дублями, дисбалансом, категориями, временным рядом, текстами, взаимодействиями |
| `common.py` | Утилиты | — | пути, `RANDOM_STATE=42`, сохранение графиков, загрузка CSV |
| `01_eda.py` | Разведочный анализ | `churn`, `housing` | типы, пропуски, дубликаты, дисбаланс, выбросы по IQR, groupby, корреляции, графики, чек-лист EDA |
| `02_preprocessing.py` | Предобработка | `churn`, `housing` | train/test split, `Pipeline`, `ColumnTransformer`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, feature engineering, клиппирование выбросов, защита от утечек |
| `03_classification.py` | Классификация | `churn`, `wine` | 8 моделей (Dummy, LogReg, KNN, SVC, NB, Tree, RF, HistGB), ROC/PR-AUC, F1, подбор порога по OOF, калибровка, мультикласс |
| `04_regression.py` | Регрессия | `housing` | 10 моделей (Linear, Ridge, Lasso, ElasticNet, KNN, SVR, Tree, RF, HistGB, Dummy), MAE/RMSE/R2/MAPE, остатки, коэффициенты |
| `05_clustering.py` | Кластеризация | `customers` | KMeans (elbow/silhouette), Agglomerative, GaussianMixture (BIC/AIC), DBSCAN, профили сегментов, PCA-визуализация |
| `06_dimensionality_reduction.py` | Снижение размерности | `digits`, `texts`, `churn` | PCA, ошибка реконструкции, TruncatedSVD для TF-IDF, `SelectKBest`, `SelectFromModel` |
| `07_anomaly_detection.py` | Поиск аномалий | `transactions` | IsolationForest, LOF, OneClassSVM, EllipticEnvelope, PR-AUC, настройка `contamination`, сравнение с supervised |
| `08_time_series.py` | Временные ряды | `sales` | тренд/сезонность, временной split, лаги, rolling, `TimeSeriesSplit`, naive baseline, Ridge/RF/HistGB, рекурсивный прогноз |
| `09_nlp.py` | NLP | `texts` | очистка текста, word/char TF-IDF, MultinomialNB/ComplementNB/LogReg/LinearSVC, macro F1, топ-признаки, новые тексты |
| `10_recommender.py` | Рекомендации | `items`, `interactions` | popularity, content-based, item-based CF, SVD, Precision@10/Recall@10/NDCG@10, cold start |
| `11_ensembles_and_tuning.py` | Ансамбли и тюнинг | `churn` | Bagging, Voting (soft), Stacking, `GridSearchCV`, `RandomizedSearchCV`, диагностика переобучения, nested CV |
| `12_interpretation_and_deployment.py` | Интерпретация и внедрение | `churn` | permutation importance, коэффициенты/odds ratio, PDP, анализ ошибок, `joblib`, чек-лист продакшена |
| `13_neural_networks.py` | Нейросети | `digits`, `housing` | MLPClassifier vs LogReg/SVC/HistGB, кривая обучения, early stopping, MLPRegressor, когда нужен Deep Learning |
| `run_all.py` | Запуск всего | — | последовательный прогон всех скриптов с проверкой кода возврата |
| `extras/` | Опционально | — | PyTorch CNN, HuggingFace-трансформеры, LightGBM/XGBoost/CatBoost; см. `extras/README.md` |

---

## Карта задач: что делать, если задание звучит так

| Формулировка задания | Куда смотреть | Основные инструменты |
|---|---|---|
| «Проведите исследовательский анализ данных» | `01_eda.py` | `describe`, `isna`, `duplicated`, IQR, `groupby`, корреляции, графики |
| «Подготовьте данные и обучите модель» | `02_preprocessing.py` | `train_test_split`, `Pipeline`, `ColumnTransformer`, imputer, scaler, OHE |
| «Бинарная классификация» | `03_classification.py` | LogReg, KNN, SVC, NB, Tree, RF, HistGB; ROC-AUC, F1, порог |
| «Многоклассовая классификация» | `03_classification.py` (wine), `09_nlp.py`, `13_neural_networks.py` | LogReg, SVC, RF, HistGB, MLP; macro/weighted F1 |
| «Дисбаланс классов» | `02_preprocessing.py`, `03_classification.py` | `stratify`, `class_weight`, подбор порога, PR-AUC, recall |
| «Регрессия, предсказать число» | `04_regression.py` | Linear/Ridge/Lasso/ElasticNet, KNN, SVR, RF, HistGB; MAE/RMSE/R2 |
| «Кластеризация без разметки» | `05_clustering.py` | KMeans, Agglomerative, GMM, DBSCAN; silhouette/CH/DB |
| «Снизить размерность / отобрать признаки» | `06_dimensionality_reduction.py` | PCA, TruncatedSVD, SelectKBest, SelectFromModel |
| «Найти аномалии/мошенничество» | `07_anomaly_detection.py` | IsolationForest, LOF, OneClassSVM, EllipticEnvelope; PR-AUC |
| «Спрогнозировать временной ряд» | `08_time_series.py` | лаги, rolling, `TimeSeriesSplit`, naive baseline, Ridge/RF/HistGB |
| «Классифицировать тексты / NLP» | `09_nlp.py` | TF-IDF word/char, NB, LogReg, LinearSVC |
| «Рекомендательная система» | `10_recommender.py` | popularity, content-based, item-CF, SVD; NDCG@K |
| «Собрать ансамбль / улучшить качество» | `11_ensembles_and_tuning.py` | Bagging, Voting, Stacking, GridSearchCV, RandomizedSearchCV |
| «Объяснить модель / сохранить в прод» | `12_interpretation_and_deployment.py` | permutation importance, PDP, odds ratio, joblib, анализ ошибок |
| «Нейросеть / глубокое обучение» | `13_neural_networks.py`, `extras/` | MLP, PyTorch CNN, HuggingFace |
| «Мультилейбл, ranking, survival и т.д.» | `extras/README.md`, раздел ниже | краткие пояснения и ориентиры |

### Универсальный шаблон решения любого ML-задания

1. **Понять задачу и метрику.** Что предсказываем? Какова цена ложной тревоги и
   пропуска? Какая метрика отражает бизнес-цель?
2. **EDA.** Размер, типы, пропуски, дубликаты, выбросы, распределение цели,
   дисбаланс, связи признаков, подозрения на утечки.
3. **Split до любых преобразований.** `train_test_split` (stratify для классов,
   time-based для времени, group split для групп). Test откладываем и не трогаем.
4. **Pipeline препроцессинга.** Imputer + scaler + encoder + feature engineering
   обучаются только на train (внутри CV — на каждом фолде).
5. **Baseline.** `DummyClassifier/Regressor`, naive/seasonal naive для рядов,
   popularity для рекомендаций. Без baseline непонятно, полезна ли модель.
6. **Кросс-валидация и несколько моделей.** `StratifiedKFold`/`KFold`/
   `TimeSeriesSplit`, единая таблица метрик, разброс по фолдам.
7. **Улучшение.** Подбор гиперпараметров, порога, ансамбли, новые признаки.
8. **Финальная оценка на test — один раз.** После выбора модели и порога.
9. **Интерпретация и анализ ошибок.** Важность признаков, PDP/SHAP, разбор FP/FN.
10. **Сохранение и внедрение.** Сохранить весь Pipeline, зафиксировать версии,
    описать ограничения, настроить мониторинг дрейфа и качества.

---

## Какую модель выбрать

### Классификация (табличные данные)

| Модель | Когда хорошо | Ограничения |
|---|---|---|
| `LogisticRegression` | Линейный baseline, много признаков, нужна интерпретация и вероятности; текст/разреженные данные | Только линейная граница; нужен scaler; не ловит сложные взаимодействия |
| `KNeighborsClassifier` | Мало признаков, локальная нелинейность, простая логика «похожие объекты» | Чувствителен к масштабу и выбросам; медленный predict; проклятие размерности |
| `SVC(kernel="rbf")` | Малые/средние данные, сложная нелинейная граница, чёткий margin | Нужен scaler; медленно на больших данных; вероятности только при `probability=True` |
| `GaussianNB` | Очень быстрый baseline, текст/высокая размерность, мало данных | Сильное допущение о независимости признаков |
| `DecisionTreeClassifier` | Нужны понятные правила, нелинейность и взаимодействия | Одиночное дерево легко переобучается; нестабильно |
| `RandomForestClassifier` | Надёжный универсал для табличных данных, устойчив к выбросам, не требует масштабирования | Хуже экстраполирует, большой размер, менее интерпретируем, чем дерево |
| `HistGradientBoostingClassifier` | Обычно лучшее качество на табличных данных среднего/большого размера, есть early stopping | Чувствителен к `learning_rate`, глубине и регуляризации; не экстраполирует тренд |
| `MLPClassifier` | Сложные нелинейности, большие данные, изображения/текст после подходящего представления | Нужны масштаб, подбор архитектуры и early stopping; на малых таблицах часто проигрывает бустингу |
| `DummyClassifier` | Обязательный baseline | Ничего не предсказывает по-настоящему |

**Метрики:** при балансе классов — accuracy/F1/macro F1; при дисбалансе —
PR-AUC, recall, precision, F1, ROC-AUC; если нужна вероятность-риск — log loss,
Brier score и калибровка. Порог классификации — отдельное бизнес-решение.

### Регрессия

| Модель | Когда хорошо | Ограничения |
|---|---|---|
| `LinearRegression` | Линейная зависимость, интерпретация коэффициентов | Чувствительна к мультиколлинеарности и выбросам |
| `Ridge` (L2) | Мультиколлинеарность, много признаков, стабильные коэффициенты | Линейная модель; нужно масштабирование для честного сравнения коэффициентов |
| `Lasso` (L1) | Нужен отбор признаков (часть коэффициентов зануляется) | При коррелирующих признаках выбирает один случайно |
| `ElasticNet` | Много коррелирующих признаков, нужен отбор + устойчивость | Больше гиперпараметров (`alpha`, `l1_ratio`) |
| `KNeighborsRegressor` | Локальная нелинейность, мало признаков | Чувствителен к масштабу/выбросам, плохо в высокой размерности |
| `SVR(kernel="rbf")` | Малые/средние данные, сложная нелинейность | Нужен scaler для X и масштаб target (`TransformedTargetRegressor`) |
| `DecisionTreeRegressor` | Нелинейность, правила, взаимодействия | Переобучается, ступенчатые прогнозы, не экстраполирует |
| `RandomForestRegressor` | Сильный универсал, устойчив к выбросам | Не экстраполирует за диапазон train, большой |
| `HistGradientBoostingRegressor` | Лучшее качество на табличных данных, ловит взаимодействия | Тюнинг, не экстраполирует тренд, чувствителен к шуму в таргете |
| `MLPRegressor` | Сложные нелинейности, большие данные | Нужны масштаб X и y, тюнинг, много данных |

**Метрики:** MAE (устойчива к выбросам, в единицах цели), RMSE (штрафует большие
ошибки), R² (доля объяснённой дисперсии), MAPE (относительная, осторожно с нулями).
Всегда проверяйте остатки: структура/воронка/изгиб означают, что модель что-то не
уловила. Для скошенной положительной цели помогает `log1p(y)` + обратное `expm1`.

### Кластеризация (без разметки)

| Алгоритм | Когда использовать | Нюансы |
|---|---|---|
| `KMeans` | Сферические кластеры примерно равного размера, нужно быстро и просто | Задаём `k`; чувствителен к масштабу и выбросам; inertia всегда падает с ростом k |
| `AgglomerativeClustering` | Иерархия, малые/средние данные, разные linkage | O(n²) по памяти; результат зависит от linkage и расстояния |
| `GaussianMixture` | Эллиптические кластеры разного размера/ориентации, мягкие вероятности | Предполагает гауссианы; число компонент по BIC/AIC |
| `DBSCAN` | Кластеры произвольной формы + шум/выбросы, число кластеров неизвестно | Чувствителен к `eps`/`min_samples`; плохо при разной плотности |
| `HDBSCAN` | Разная плотность кластеров (внешняя библиотека) | Тоже требует настройки и интерпретации |

**Метрики:** silhouette (−1…1, выше лучше), Calinski-Harabasz (выше лучше),
Davies-Bouldin (ниже лучше), BIC/AIC для GMM; при наличии эталона — ARI, NMI.
Обязательно смотрите профили кластеров и проверяйте бизнес-смысл.

### Поиск аномалий

| Метод | Когда использовать | Нюансы |
|---|---|---|
| `IsolationForest` | Универсальный быстрый baseline для табличных данных | Не требует масштабирования; `contamination` задаёт ожидаемую долю аномалий |
| `LocalOutlierFactor` | Локальные выбросы (плотность соседей) | Нужен scaler; для новых данных `novelty=True`; O(n²) на больших данных |
| `OneClassSVM` | Малые/средние данные, компактная «нормальная» область | Чувствителен к `gamma`, `nu`, масштабу; плохо масштабируется |
| `EllipticEnvelope` | Данные похожи на многомерную гауссиану | Ломается на негауссовых/мультимодальных данных |
| Autoencoder / GAN | Сложные структуры: изображения, временные ряды | Нужен Deep Learning и много нормальных данных |

**Метрики:** если разметка есть — precision/recall/F1, PR-AUC, Recall@K
(доля аномалий в топ-K). Без разметки — экспертиза топа, стоимость проверки,
доля флагов, стабильность. Accuracy бесполезна при 99% нормальных объектов.

### Временные ряды

| Подход | Когда использовать | Нюансы |
|---|---|---|
| Naive / Seasonal naive / MA | Обязательный baseline | Seasonal naive силён при выраженной сезонности |
| ETS / Holt-Winters / SARIMA | Один ряд, тренд + сезонность | Нужны стационарность/диагностика остатков; `statsmodels` |
| Prophet | Бизнес-ряды с праздниками и пропусками | Осторожно с настройками, не панацея |
| Ridge/ElasticNet на лагах | Быстрый ML-baseline, линейный тренд | Лаги и rolling только по прошлому (`shift(1)`) |
| RF / GradientBoosting на лагах | Много рядов, экзогенные признаки, нелинейность | Не экстраполируют тренд за пределы train |
| LSTM/GRU/Transformer/N-BEATS | Большие данные, длинные зависимости | Много ресурсов и данных; аккуратная временная валидация |

**Правила:** split только по времени, `TimeSeriesSplit`, лаги/rolling только из
прошлого, экзогенные признаки должны быть известны на момент прогноза, оценка на
том горизонте, который нужен бизнесу (1 шаг vs 30/90 дней), прямое обучение на
горизонт или рекурсивный прогноз, метрики MAE/RMSE/MAPE/sMAPE/MASE.

### NLP

| Подход | Когда использовать | Нюансы |
|---|---|---|
| TF-IDF + MultinomialNB/ComplementNB | Очень быстрый baseline, мало данных, много классов | Разреженные признаки, простая модель |
| TF-IDF word + char_wb + LogReg/LinearSVC | Основной рабочий baseline для классификации текстов | Word n-grams + char n-grams устойчивы к опечаткам и морфологии; LinearSVC не даёт вероятностей |
| FastText / эмбеддинги | Мало данных, нужна семантика/похожесть слов | Внешние модели/библиотеки |
| BERT/ruBERT/трансформеры | Сложная семантика, контекст, ирония; достаточно данных (1000+ примеров) | Дороже, нужен GPU/тюнинг; для 200 текстов TF-IDF часто не хуже |

**Правила:** vectorizer обучается только на train (внутри Pipeline), macro F1 при
дисбалансе классов, анализ confusion matrix и топ-признаков, проверка на новых
текстах, осторожность со стоп-словами (например, частица «не»).

### Рекомендательные системы

| Подход | Когда использовать | Нюансы |
|---|---|---|
| Popularity | Baseline, новый пользователь, нет истории | Не персонализирует, усиливает популярность |
| Content-based | Есть признаки товаров/пользователей, холодный старт товаров | Не находит неожиданные межкатегорийные связи; зависит от метаданных |
| User-based CF | «Похожие пользователи покупали…» | Плохо масштабируется по пользователям, разреженность |
| Item-based CF | «С этим товаром часто покупают…» | Стабильнее, хорошо для e-commerce; холодный старт новых товаров |
| Matrix factorization (SVD/ALS/NMF) | Большие разреженные матрицы, латентные предпочтения | Сложнее интерпретировать; нужен тюнинг факторов/регуляризации |
| Гибриды, LightFM, SASRec/BERT4Rec, learning-to-rank | Сложные системы, последовательности, ранжирование | Нужны данные и инфраструктура |

**Метрики:** Precision@K, Recall@K, MAP@K, NDCG@K, HitRate@K; покрытие каталога,
разнообразие, новизна; онлайн — CTR, конверсия, выручка, retention. Обязательно
исключать уже увиденные товары и не смешивать test с train.

### Нейросети и Deep Learning

- **MLP (sklearn)** — базовые полносвязные сети для табличных/небольших данных:
  масштабирование, `alpha` (L2), `early_stopping`, разумный размер сети.
- **CNN** (PyTorch/TensorFlow) — изображения: свёртки, pooling, BatchNorm, dropout,
  аугментации, transfer learning (ResNet/EfficientNet). См. `extras/pytorch_cnn_digits.py`.
- **RNN/LSTM/GRU → Transformer** — последовательности и временные ряды.
- **BERT/ruBERT и другие трансформеры** — NLP: предобучение + fine-tuning. См.
  `extras/huggingface_text.py`.
- **Autoencoder / GAN / Diffusion** — сжатие, аномалии, генерация.

**Когда DL оправдан:** изображения/видео/звук/текст/графы, большие данные, сложные
нелинейности, есть GPU/время или готовая pretrained-модель. **Когда классика лучше:**
табличные данные малого/среднего размера (там обычно побеждает градиентный бустинг),
мало данных, нужна интерпретируемость и быстрый запуск.

### Редкие и соседние типы заданий (кратко)

- **Мультилейбл-классификация** (у объекта несколько меток одновременно):
  `OneVsRestClassifier`/`MultiOutputClassifier`, для каждой метки свой порог;
  метрики micro/macro F1, Hamming loss, precision@k.
- **Многоцелевая регрессия:** `MultiOutputRegressor` или `RegressorChain`.
- **Ранжирование/поиск:** BM25, LambdaMART, CatBoost Ranker, LightGBM ranker;
  метрики MAP@K, NDCG@K, MRR.
- **Анализ выживаемости** (цензурированные данные): Cox PH, Random Survival Forest,
  `lifelines`/`scikit-survival`; метрика concordance index (C-index).
- **Полу-обучение с учителем:** `SelfTrainingClassifier`, pseudo-labeling,
  label propagation — когда разметки мало.
- **Графы:** node/edge classification, node2vec, GCN/GAT (`PyTorch Geometric`).
- **Генеративные модели:** VAE, GAN, diffusion; оценивайте качество генерации
  отдельно (FID, human eval), а не accuracy.
- **Причинный вывод / uplift:** A/B-тесты, DoWhy, uplift-модели — это не обычное
  supervised-предсказание, важна идентификация эффекта.
- **RL:** отдельная парадигма (агент, среда, награда); Gymnasium +
  Stable-Baselines3.

---

## Метрики: формулы и когда какую брать

### Классификация

| Метрика | Формула/смысл | Когда использовать |
|---|---|---|
| Accuracy | (TP+TN)/(TP+TN+FP+FN) | Только при сбалансированных классах и равной цене ошибок |
| Precision | TP/(TP+FP) | Дорогая ложная тревога (спам, антифрод-блокировка) |
| Recall | TP/(TP+FN) | Дорогой пропуск (болезнь, отток, мошенничество) |
| F1 | 2·P·R/(P+R) | Компромисс P/R, дисбаланс |
| ROC-AUC | Площадь под TPR-FPR; вероятность, что случайный «1» получил больший скор, чем «0» | Сравнение ранжирования, устойчиво к порогу; менее информативна при сильном дисбалансе |
| PR-AUC (AP) | Площадь под Precision-Recall | Сильный дисбаланс, редкий положительный класс |
| Log loss / Brier | Штраф за уверенные неверные вероятности / квадрат ошибки вероятности | Когда важна калибровка вероятностей и риск |

Для мультикласса: **macro** — среднее по классам (все классы равноправны),
**weighted** — с учётом размера классов, **micro** — агрегирует все решения
(для мультикласса при single-label совпадает с accuracy). Для дисбаланса в
мультиклассе смотрите macro F1 и confusion matrix по классам.

### Регрессия

- **MAE** = (1/n)·Σ|yᵢ − ŷᵢ| — в единицах цели, устойчива к выбросам.
- **MSE** = (1/n)·Σ(yᵢ − ŷᵢ)²; **RMSE** = √MSE — в единицах цели, штрафует большие промахи.
- **R²** = 1 − SS_res/SS_tot — доля объяснённой дисперсии (1 — идеал, 0 — уровень
  среднего, <0 — хуже среднего).
- **MAPE** = (100%/n)·Σ|(yᵢ − ŷᵢ)/yᵢ| — относительная ошибка в %; ломается при y≈0.

### Кластеризация, рекомендации, временные ряды

- **Silhouette** = (b − a)/max(a, b), где a — среднее расстояние до своего
  кластера, b — до ближайшего чужого; от −1 до 1, выше лучше.
- **Calinski-Harabasz** — отношение межкластерной дисперсии к внутрикластерной
  (выше лучше); **Davies-Bouldin** — среднее отношение разбросов к расстоянию
  между кластерами (ниже лучше); **BIC/AIC** — для выбора числа компонент GMM.
- **Precision@K** = релевантные в топ-K / K; **Recall@K** = найденные релевантные /
  все релевантные; **NDCG@K** = DCG@K/IDCG@K, где DCG = Σ relᵢ/log₂(i+1) —
  учитывает позицию в списке.
- **Временные ряды:** MAE, RMSE, MAPE, sMAPE, MASE (ошибка относительно naive).
  Всегда сравнивайте с naive/seasonal naive baseline.

---

## Утечки данных и типичные ошибки

1. **Fit препроцессора на всём датасете до split** — scaler/imputer/vectorizer/
   PCA/отбор признаков должны обучаться только на train (внутри Pipeline — на
   каждом фолде CV).
2. **Дубликаты до split** — один и тот же объект в train и test завышает метрику.
   Удаляйте дубликаты до разделения.
3. **Target leakage** — признак, который стал известен после события или кодирует
   ответ (например, `total_charges` после ухода клиента, ID с номером класса).
4. **Подбор порога/гиперпараметров/модели по test** — test используется один раз
   в самом конце; для выбора — CV или отдельная validation-выборка.
5. **Случайный split во временных рядах** — только хронологический split и
   `TimeSeriesSplit`; лаги/rolling только из прошлого (`shift(1)`).
6. **SMOTE/oversampling до split или на test** — только к train, после split.
7. **Group leakage** — несколько записей одного пациента/пользователя/клиента в
   разных частях выборки; нужен `GroupKFold`/`GroupShuffleSplit`.
8. **Дисбаланс и accuracy** — 95% accuracy при 5% редкого класса может означать
   «всегда предсказываем 0»; смотрите precision/recall/F1/PR-AUC.
9. **Забыли baseline** — Dummy/naive/popularity; без него непонятна польза модели.
10. **Нет масштабирования** для LogReg, KNN, SVM, PCA, MLP; деревьям и бустингу
    масштаб не нужен.
11. **Переобучение на CV** — подбирая много параметров по одному и тому же CV,
    оценка становится оптимистичной; для честной оценки используйте nested CV.
12. **Некорректная интерпретация** — корреляция/важность признака не равна
    причинно-следственной связи; permutation importance искажается коррелирующими
    признаками; PDP предполагает независимость признаков.

---

## Мини-шпаргалка по синтаксису scikit-learn

### 1. Split + Pipeline препроцессинга

```python
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])
preprocessor = ColumnTransformer([
    ("num", num_pipe, numeric_cols),
    ("cat", cat_pipe, categorical_cols),
])
model = Pipeline([
    ("prep", preprocessor),
    ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
])
model.fit(X_train, y_train)          # fit препроцессора только на train!
```

### 2. Кросс-валидация и сравнение моделей

```python
from sklearn.model_selection import StratifiedKFold, cross_validate

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_validate(
    model, X_train, y_train, cv=cv,
    scoring={"roc_auc": "roc_auc", "f1": "f1", "recall": "recall"},
    n_jobs=-1,
)
print(scores["test_roc_auc"].mean(), scores["test_f1"].mean())
```

### 3. Подбор гиперпараметров и порога

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, cross_val_predict

tuned = Pipeline([
    ("prep", preprocessor),
    ("clf", HistGradientBoostingClassifier(random_state=42)),
])
grid = GridSearchCV(
    tuned,
    param_grid={
        "clf__learning_rate": [0.03, 0.08],
        "clf__max_leaf_nodes": [7, 15],
    },                                     # имена параметров: <имя_шага>__<параметр>
    scoring="roc_auc", cv=cv, n_jobs=-1, refit=True,
)
grid.fit(X_train, y_train)
best = grid.best_estimator_

# Порог подбираем по out-of-fold вероятностям на train, НЕ по test:
oof = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
# thresholds = np.arange(0.05, 0.95, 0.01); выбираем порог по F1/recall/business cost
```

### 4. Сохранение и загрузка

```python
import joblib

joblib.dump(best, "artifacts/model.joblib")   # сохраняем ВЕСЬ Pipeline
loaded = joblib.load("artifacts/model.joblib")
loaded.predict_proba(new_raw_dataframe)       # на вход — сырые колонки
```

---

## Учебные датасеты (`data/`)

| Файл | Строк | Задача | Заложенные особенности |
|---|---:|---|---|
| `churn.csv` | 1512 | Бинарная классификация | Пропуски в `age`, `monthly_charges`, `total_charges`; дубликаты; дисбаланс ~18% |
| `housing.csv` | 1400 | Регрессия | Категориальные `district`, `renovation`; пропуски; 5 выбросов по площади |
| `customers.csv` | 900 | Кластеризация | 4 латентных сегмента, разный масштаб признаков |
| `texts.csv` | 200 | NLP-классификация | 4 класса обращений в поддержку по 50 примеров |
| `sales.csv` | 1096 | Временной ряд | Тренд, недельная и годовая сезонность, промо, шум |
| `transactions.csv` | 2870 | Поиск аномалий | ~2.4% мошенничества, скрытая разметка `is_fraud` для проверки |
| `items.csv` + `interactions.csv` | 60 + 3622 | Рекомендации | 240 пользователей, 5 категорий, разреженные оценки 1–5 |
| `digits.csv` | 1797 | Мультикласс / CV / DL | 64 пикселя 8×8, 10 классов (из sklearn `load_digits`) |

Все датасеты генерируются `00_generate_data.py` с `RANDOM_STATE=42`.

---

## Опциональные материалы

В папке `extras/` лежат шаблоны, требующие дополнительных библиотек
(`pip install -r requirements-optional.txt`):

- `extras/pytorch_cnn_digits.py` — CNN на PyTorch для изображений 8×8 (DataLoader,
  свёртки, обучение, eval, accuracy).
- `extras/huggingface_text.py` — готовый трансформер для тональности русского
  текста и псевдокод fine-tuning под свои классы.
- `extras/boosting_libraries.py` — LightGBM, XGBoost, CatBoost в едином Pipeline.
- `extras/README.md` — что ещё посмотреть (SHAP, Optuna, statsmodels, pymorphy3,
  imbalanced-learn) и краткие заметки по редким типам задач.

Основные скрипты `00–13` от этих библиотек не зависят.

---

## Чек-лист перед сдачей задания

- [ ] Понятна задача, целевая переменная и метрика (обоснована).
- [ ] EDA: размер, типы, пропуски, дубликаты, выбросы, дисбаланс, графики.
- [ ] Split сделан до препроцессинга; test не использовался для выбора.
- [ ] Есть Pipeline; неизвестные категории и пропуски обрабатываются.
- [ ] Есть baseline (Dummy/naive/popularity) и сравнение с ним.
- [ ] Несколько моделей сравнены по CV с разумными метриками и разбросом.
- [ ] Гиперпараметры/порог подобраны честно (CV/OOF, не test).
- [ ] Финальные метрики на test посчитаны один раз, есть confusion matrix/графики.
- [ ] Проверены остатки/ошибки/интерпретация; нет утечек.
- [ ] Код воспроизводим (`random_state`), модель сохранена, выводы оформлены.
