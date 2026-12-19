# extras/ — опциональные материалы

Эти файлы **не входят** в основной `run_all.py`, потому что требуют тяжёлых или
дополнительных библиотек. Установить их можно командой:

```bash
pip install -r requirements-optional.txt
```

| Файл | Что внутри | Нужны библиотеки |
|---|---|---|
| `pytorch_cnn_digits.py` | Свёрточная сеть (CNN) на PyTorch для изображений 8×8: DataLoader, обучение, eval, accuracy | `torch` |
| `huggingface_text.py` | Готовый трансформер для тональности русского текста + псевдокод fine-tuning под свои классы | `transformers`, `torch` |
| `boosting_libraries.py` | LightGBM, XGBoost, CatBoost в едином Pipeline с CV и ROC-AUC | `lightgbm`, `xgboost`, `catboost` |

## Что ещё стоит знать (кратко)

- **SHAP / LIME** — локальная интерпретация моделей (`pip install shap`). См. также
  `12_interpretation_and_deployment.py`, где есть permutation importance и PDP.
- **Optuna** — байесовская оптимизация гиперпараметров вместо Grid/RandomizedSearch
  (`pip install optuna`).
- **statsmodels** — ADF/KPSS тесты стационарности, SARIMAX, Holt-Winters, сезонная
  декомпозиция для `08_time_series.py`.
- **pymorphy3** — лемматизация русского текста для NLP-пайплайна из `09_nlp.py`.
- **imbalanced-learn** — SMOTE, RandomUnderSampler, EasyEnsemble; применять **только
  к train** после split и никогда к test.
- **Другие типы задач**, не разобранные кодом подробно:
  - *анализ выживаемости* (цензурированные данные) — Cox PH, Random Survival Forest,
    `lifelines`/`scikit-survival`;
  - *поиск/ранжирование* — BM25, learning-to-rank (LambdaMART), метрики MAP/NDCG;
  - *графовые задачи* — node2vec, GCN/GAT (PyTorch Geometric);
  - *временные ряды с иерархией/интервалами* — квантильная регрессия, conformal
    prediction, probabilistic forecasting;
  - *генеративные модели* — GAN, VAE, diffusion (PyTorch);
  - *RL* — это отдельная парадигма (агент, среда, награда), не классический ML;
    смотрите Gymnasium + Stable-Baselines3.
