# -*- coding: utf-8 -*-
"""Визуализация результата проверки: разметка лица и панель вердикта."""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = r"C:\Windows\Fonts"
FONT_BOLD = os.path.join(FONT_DIR, "arialbd.ttf")
FONT_REG = os.path.join(FONT_DIR, "arial.ttf")

COLORS = {"pass": (34, 139, 58), "warn": (214, 138, 12), "fail": (196, 40, 40)}


def _font(path: str, size: int):
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def draw_result(rgb: np.ndarray, report: Dict[str, Any], face=None) -> Image.Image:
    """Возвращает изображение с рамкой лица, ключевыми точками и панелью вердикта."""
    img = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).convert("RGB")
    w, h = img.size
    scale = max(w, h) / 1000.0
    d = ImageDraw.Draw(img, "RGBA")
    color = COLORS.get(report["verdict"], (80, 80, 80))
    lw = max(2, int(3 * scale))

    if face is not None:
        x0, y0, x1, y1 = face.bbox
        d.rectangle([x0, y0, x1, y1], outline=color + (255,), width=lw)
        r = max(3, int(6 * scale))
        for pt in (face.left_eye, face.right_eye):
            if pt:
                cx, cy = pt
                d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(30, 90, 200, 255),
                          width=lw)
        if face.mouth:
            mx, my = face.mouth
            d.ellipse([mx - r, my - r, mx + r, my + r], outline=(150, 60, 160, 255), width=lw)

    # панель снизу
    band_h = int(66 * scale)
    d.rectangle([0, h - band_h, w, h], fill=(255, 255, 255, 225))
    d.line([0, h - band_h, w, h - band_h], fill=color + (255,), width=lw)

    f_big = _font(FONT_BOLD, int(26 * scale))
    f_small = _font(FONT_REG, int(19 * scale))
    d.text((int(14 * scale), h - band_h + int(8 * scale)),
           report["verdict_text"], font=f_big, fill=color + (255,))
    d.text((int(14 * scale), h - band_h + int(40 * scale)),
           f"ИОК {report['iqs']:.1f} / 100   ·   профиль: {report['profile']}"
           f"   ·   лиц в кадре: {report['faces']}",
           font=f_small, fill=(40, 40, 40, 255))
    return img


def save_result(path: str, rgb: np.ndarray, report: Dict[str, Any], face=None) -> str:
    img = draw_result(rgb, report, face)
    img.save(path)
    return path
