# -*- coding: utf-8 -*-
"""Запускает все основные скрипты шпаргалки по очереди и проверяет, что всё работает.

Использование:
    python run_all.py
    python run_all.py --skip-generate   # не перегенерировать data/ (быстрее)

Каждый скрипт самостоятелен, поэтому при желании запускайте их по отдельности.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    "00_generate_data.py",
    "01_eda.py",
    "02_preprocessing.py",
    "03_classification.py",
    "04_regression.py",
    "05_clustering.py",
    "06_dimensionality_reduction.py",
    "07_anomaly_detection.py",
    "08_time_series.py",
    "09_nlp.py",
    "10_recommender.py",
    "11_ensembles_and_tuning.py",
    "12_interpretation_and_deployment.py",
    "13_neural_networks.py",
    "14_grouped_data.py",
    "15_dependencies_and_multiclass.py",
    "16_export_and_presentation.py",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Запуск всех скриптов шпаргалки")
    parser.add_argument(
        "--skip-generate",
        action="store_true",
        help="пропустить 00_generate_data.py (использовать уже готовые CSV в data/)",
    )
    args = parser.parse_args()

    scripts = SCRIPTS[1:] if args.skip_generate else SCRIPTS
    total_start = time.perf_counter()
    for i, script in enumerate(scripts, 1):
        print(f"\n{'#' * 78}\n# [{i}/{len(scripts)}] {script}\n{'#' * 78}", flush=True)
        start = time.perf_counter()
        result = subprocess.run([sys.executable, script], cwd=ROOT)
        elapsed = time.perf_counter() - start
        if result.returncode != 0:
            print(f"\n[ОШИБКА] {script} завершился с кодом {result.returncode}", flush=True)
            sys.exit(result.returncode)
        print(f"\n[OK] {script} ({elapsed:.1f} с)", flush=True)

    print(f"\nВсе скрипты выполнены успешно за {time.perf_counter() - total_start:.1f} с.")


if __name__ == "__main__":
    main()
