# -*- coding: utf-8 -*-
"""Модуль контроля качества изображения лица (учебный проект).

Пакет реализует конвейер: обнаружение лица -> расчёт частных показателей ->
нормирование и агрегирование -> решение и рекомендации -> отчёт и визуализация.
"""
from .config import get_profile, list_profiles, save_profile
from .detect import detect_faces
from .metrics import METRIC_META, compute_metrics, load_image
from .report import CSV_HEADER, evaluate, to_csv_row, to_json
from .visualize import draw_result, save_result

__all__ = [
    "get_profile", "list_profiles", "save_profile",
    "detect_faces", "compute_metrics", "load_image", "METRIC_META",
    "evaluate", "to_json", "to_csv_row", "CSV_HEADER",
    "draw_result", "save_result",
]
__version__ = "1.0.0"
