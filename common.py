# -*- coding: utf-8 -*-
"""Общие настройки и утилиты для всех скриптов шпаргалки.

Запускать скрипты можно из любой папки:
    python 01_eda.py
Все пути строятся относительно расположения этого файла.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

# Agg - неинтерактивный backend: графики сохраняются в файлы и не открывают окна.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
FIGURES_DIR = ROOT / "reports" / "figures"

RANDOM_STATE = 42

plt.rcParams.update(
    {
        "figure.figsize": (9, 5),
        "figure.dpi": 110,
        "font.family": "DejaVu Sans",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.unicode_minus": False,
    }
)


def ensure_dirs() -> None:
    """Создаёт папки для данных, артефактов и графиков."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def section(title: str) -> None:
    """Красивый заголовок раздела в консоли."""
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def savefig(fig, filename: str) -> Path:
    """Сохраняет график в reports/figures и закрывает фигуру."""
    ensure_dirs()
    path = FIGURES_DIR / filename
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[график сохранён] {path.relative_to(ROOT)}")
    return path


def load_csv(name: str):
    """Читает CSV из data/ с понятной ошибкой, если данных ещё нет."""
    import pandas as pd

    path = DATA_DIR / name
    if not path.exists():
        raise FileNotFoundError(
            f"Нет файла {path}. Сначала запустите: python 00_generate_data.py"
        )
    return pd.read_csv(path)
