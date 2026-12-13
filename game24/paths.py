"""Общие пути для генерации данных, обучения и оценки."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RUNS = ROOT / "runs"
QWEN = "Qwen/Qwen2.5-Math-7B"
BASE = RUNS / "base" / "final"


def require_base():
    if not BASE.is_dir():
        raise FileNotFoundError(
            f"Нет общей модели в {BASE}. Сначала выполните python -m game24.train_sft base"
        )
    return str(BASE)
