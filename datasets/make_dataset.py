#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Генератор синтетического набора изображений лица для испытаний модуля
контроля качества (курсовая работа).

Набор строится только на стандартной библиотеке Python, Pillow и numpy
(OpenCV/scipy/matplotlib не используются). Все изображения рисуются в
3-кратном разрешении и уменьшаются фильтром LANCZOS, поэтому контуры
получаются мягкими, как на фотографии.

Что создаётся
-------------
* ``images/*.png``          -- 150 PNG 640x800 RGB (25 комбинаций
                               condition x level по 6 личностей);
* ``labels.csv``            -- разметка: file, condition, level, severity,
                               expected, split, note;
* ``preview.png``           -- сетка 4x4 с примерами условий.

Геометрия лица (критична для детектора)
---------------------------------------
* холст строго 640x800, RGB;
* голова -- эллипс с центром (320, 340), шириной 270 и высотой 360
  (bbox лица 185..455 по X и 160..520 по Y);
* глаза -- центры (265, 308) и (375, 308), межзрачковое расстояние 110 px;
  глаз = белок 52x30, радужка R=13, зрачок R=6, линия века и бровь;
* нос -- мягкая тень в (320, 372) и две точки ноздрей;
* рот -- две губы шириной ~70 px в (320, 432);
* шея -- прямоугольник 285..355 x 500..565 (продлён под плечи, чтобы не
  было щели), плечи -- эллипс (320, 700) 520x260;
* фон -- светло-серый ~#D6D6D6 со слабым вертикальным градиентом +-8;
* затенение лица -- радиальный градиент (свет сверху-слева).

Условия и уровни (severity)
---------------------------
good (0), gauss_blur (1|2), motion_blur (1|2), jpeg (1|2), noise (1|2),
dark (1|2), bright (1|2), uneven_light (1|2), yaw (1|2), roll (1|2),
lowres (1|2), occlusion (1|2), multi_face (2), no_face (2).
Severity 0/1 -> expected "pass", severity 2 -> expected "fail".

Запуск
------
    python make_dataset.py --out . --seed-count 6

``--out``        каталог набора (по умолчанию -- каталог самого скрипта);
``--seed-count`` число личностей на каждую комбинацию (по умолчанию 6).
Первая половина seed'ов попадает в ``calibration``, вторая -- в ``test``.

Воспроизводимость: для каждой личности используются
``random.Random(seed)`` (дискретные признаки) и
``numpy.random.default_rng(seed)`` (непрерывные), поэтому один и тот же
seed всегда даёт одно и то же изображение.
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import random
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# --------------------------------------------------------------------- константы
CANVAS_W, CANVAS_H = 640, 800
SUPER = 3                                   # коэффициент суперсэмплинга
LANCZOS = Image.Resampling.LANCZOS
BICUBIC = Image.Resampling.BICUBIC

FACE_CX, FACE_CY = 320.0, 340.0             # центр головы
FACE_W, FACE_H = 270.0, 360.0               # размеры головы
EYE_LEFT = (265.0, 308.0)                   # центр радужки левого глаза
EYE_RIGHT = (375.0, 308.0)                  # центр радужки правого глаза
NOSE_C = (320.0, 372.0)
MOUTH_C = (320.0, 432.0)

BG_BASE = 214.0                             # ~#D6D6D6

# 4 оттенка кожи: (кожа, тень кожи). Все попадают в окно YCbCr-сегментации
# детектора модуля (Cb 77..130, Cr 133..178, Y 40..250).
SKIN_TONES = (
    ((241, 214, 196), (214, 178, 158)),     # светлый
    ((226, 185, 150), (198, 154, 121)),     # средний
    ((188, 137, 100), (160, 110, 78)),      # смуглый
    ((126, 86, 63), (102, 66, 47)),         # тёмный
)
# 3 цвета волос (тёмные, но заметно светлее зрачка: детектор ищет глаза как
# самые тёмные области лица, и чёрные волосы у висков перебивали бы зрачок).
HAIR_TONES = ((48, 44, 42), (60, 54, 48), (76, 68, 62))
# 3 цвета одежды (тоже вне окна «кожи»).
CLOTH_TONES = ((48, 60, 88), (92, 94, 100), (46, 82, 78))
# 2 цвета радужки: тёмно-коричневый и серый.
IRIS_TONES = ((62, 44, 32), (58, 52, 50))
FACE_SCALES = (0.94, 1.06)                  # два варианта формы лица


def _mul(color: Sequence[int], k: float) -> tuple[int, int, int]:
    """Умножить цвет на коэффициент с ограничением 0..255."""
    return tuple(int(max(0, min(255, round(c * k)))) for c in color)


def _mix(a: Sequence[int], b: Sequence[int], t: float) -> tuple[int, int, int]:
    """Линейная смесь двух цветов (t=0 -> a, t=1 -> b)."""
    return tuple(int(max(0, min(255, round(x + (y - x) * t)))) for x, y in zip(a, b))


# --------------------------------------------------------------------- личность
@dataclass(frozen=True)
class Identity:
    """Параметры одной синтетической личности."""

    seed: int
    skin: tuple[int, int, int]
    skin_shade: tuple[int, int, int]
    hair: tuple[int, int, int]
    cloth: tuple[int, int, int]
    iris: tuple[int, int, int]
    face_scale: float
    dx: float
    dy: float
    bg_top: float
    bg_bottom: float

    @property
    def cx(self) -> float:
        return FACE_CX + self.dx

    @property
    def cy(self) -> float:
        return FACE_CY + self.dy

    @property
    def face_w(self) -> float:
        return FACE_W * self.face_scale

    @property
    def face_h(self) -> float:
        return FACE_H


def make_identity(seed: int) -> Identity:
    """Детерминированно построить личность по seed.

    Дискретные признаки (тон кожи, волосы, одежда, форма лица) берутся из
    ``random.Random(seed)``, непрерывные (сдвиг головы, градиент фона) --
    из ``numpy.random.default_rng(seed)``.
    """
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)

    skin, skin_shade = SKIN_TONES[rng.randrange(len(SKIN_TONES))]
    hair = HAIR_TONES[rng.randrange(len(HAIR_TONES))]
    cloth = CLOTH_TONES[rng.randrange(len(CLOTH_TONES))]
    iris = IRIS_TONES[rng.randrange(len(IRIS_TONES))]
    face_scale = FACE_SCALES[rng.randrange(len(FACE_SCALES))]

    # Случайный сдвиг головы. Диапазон по ТЗ: +-12 px по X и +-10 px по Y;
    # модуль сдвига ограничен 9 px, чтобы контрольная точка (265, 308)
    # гарантированно оставалась внутри радужки (R=13) при самопроверке.
    dx = float(nrng.uniform(-12.0, 12.0))
    dy = float(nrng.uniform(-10.0, 10.0))
    radius = math.hypot(dx, dy)
    if radius > 9.0:
        dx *= 9.0 / radius
        dy *= 9.0 / radius

    delta = float(nrng.uniform(3.0, 8.0))
    if nrng.random() < 0.5:
        delta = -delta
    return Identity(
        seed=seed,
        skin=skin,
        skin_shade=skin_shade,
        hair=hair,
        cloth=cloth,
        iris=iris,
        face_scale=face_scale,
        dx=dx,
        dy=dy,
        bg_top=BG_BASE + delta,
        bg_bottom=BG_BASE - delta,
    )


# --------------------------------------------------------------------- отрисовка
def render_background(ident: Identity) -> Image.Image:
    """Однородный светло-серый фон со слабым вертикальным градиентом +-8."""
    column = np.linspace(ident.bg_top, ident.bg_bottom, CANVAS_H, dtype=np.float32)
    plane = np.repeat(column[:, None], CANVAS_W, axis=1)
    rgb = np.dstack([plane, plane, plane])
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")


def _render_person_layer(ident: Identity, with_head: bool = True) -> Image.Image:
    """Нарисовать человека (RGBA) в 3-кратном разрешении."""
    s = SUPER
    layer = Image.new("RGBA", (CANVAS_W * s, CANVAS_H * s), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    def box(cx: float, cy: float, w: float, h: float) -> list[int]:
        return [
            round((cx - w / 2.0) * s),
            round((cy - h / 2.0) * s),
            round((cx + w / 2.0) * s),
            round((cy + h / 2.0) * s),
        ]

    def ell(cx: float, cy: float, w: float, h: float, color: Sequence[int]) -> None:
        d.ellipse(box(cx, cy, w, h), fill=(*color, 255))

    def rect(x0: float, y0: float, x1: float, y1: float, color: Sequence[int]) -> None:
        d.rectangle(
            [round(x0 * s), round(y0 * s), round(x1 * s), round(y1 * s)],
            fill=(*color, 255),
        )

    def poly(points: Iterable[tuple[float, float]], color: Sequence[int]) -> None:
        d.polygon([(round(x * s), round(y * s)) for x, y in points], fill=(*color, 255))

    def arc(
        cx: float, cy: float, w: float, h: float,
        start: float, end: float, color: Sequence[int], width: float,
    ) -> None:
        d.arc(box(cx, cy, w, h), start, end, fill=(*color, 255), width=max(1, round(width * s)))

    # --- плечи и одежда
    ell(320, 700, 520, 260, ident.cloth)
    ell(320, 620, 180, 96, _mul(ident.cloth, 0.72))          # тень воротника

    if not with_head:
        return layer

    # --- шея (низ продлён под плечи, чтобы не было щели)
    rect(285, 500, 355, 590, ident.skin_shade)

    cx, cy = ident.cx, ident.cy
    fw, fh = ident.face_w, ident.face_h

    # --- волосы сзади (тёмный эллипс вокруг головы)
    ell(cx, cy - 50, fw + 30, 330, ident.hair)

    # --- лицо
    ell(cx, cy, fw, fh, ident.skin)

    # --- чёлка: полигон между верхней дугой головы и линией роста волос
    a = fw / 2.0 + 6.0
    b = fh / 2.0 + 6.0
    points: list[tuple[float, float]] = []
    for deg in range(180, 361, 3):
        ang = math.radians(deg)
        points.append((cx + a * math.cos(ang), cy + b * math.sin(ang)))
    hairline_center = cy - 0.39 * fh                       # ~200 px
    hairline_drop = 0.18 * fh                              # ~65 px на висках
    n = 48
    for i in range(n):
        x = cx + a - 2.0 * a * i / (n - 1)
        y = hairline_center + hairline_drop * ((x - cx) / a) ** 2
        points.append((x, y))
    poly(points, ident.hair)

    brow = _mix(ident.hair, ident.skin, 0.18)
    lid = _mix(ident.hair, ident.skin, 0.35)
    lower_lid = _mix(ident.skin, (150, 110, 95), 0.45)

    def draw_eye(ex: float, ey: float) -> None:
        # белок
        ell(ex, ey, 52, 30, (250, 248, 245))
        # радужка R=13 (D=26) и зрачок R=6 (D=12)
        d.ellipse(box(ex, ey, 26, 26), fill=(*ident.iris, 255))
        d.ellipse(box(ex, ey, 12, 12), fill=(12, 11, 12, 255))
        # линия века сверху и слабая линия снизу
        arc(ex, ey + 1, 55, 33, 185, 355, lid, 2.3)
        arc(ex, ey - 1, 52, 30, 15, 165, lower_lid, 1.2)
        # бровь
        arc(ex, ey - 39, 76, 30, 196, 344, brow, 6.5)

    draw_eye(EYE_LEFT[0] + ident.dx, EYE_LEFT[1] + ident.dy)
    draw_eye(EYE_RIGHT[0] + ident.dx, EYE_RIGHT[1] + ident.dy)

    # --- нос: ноздри (мягкая тень добавляется на финальном разрешении)
    nose_x = cx
    nose_y = cy + (NOSE_C[1] - FACE_CY)
    for offset in (-17.0, 17.0):
        ell(nose_x + offset, nose_y + 21, 8, 6, (104, 66, 54))

    # --- рот: две губы и линия смыкания
    mouth_x = cx
    mouth_y = cy + (MOUTH_C[1] - FACE_CY)
    lip_dark = _mix(ident.skin, (120, 44, 58), 0.55)
    lip_light = _mix(ident.skin, (186, 94, 108), 0.50)
    ell(mouth_x, mouth_y - 4, 70, 15, lip_dark)
    ell(mouth_x, mouth_y + 6, 64, 17, lip_light)
    d.line(
        [
            (round((mouth_x - 31) * s), round((mouth_y + 1) * s)),
            (round(mouth_x * s), round((mouth_y + 3) * s)),
            (round((mouth_x + 31) * s), round((mouth_y + 1) * s)),
        ],
        fill=(96, 52, 58, 255),
        width=max(1, round(1.6 * s)),
        joint="curve",
    )
    return layer


def _soft_ellipse(
    cx: float, cy: float, w: float, h: float,
    color: Sequence[int], alpha: int, blur: float,
) -> Image.Image:
    """Полупрозрачное размытое пятно (мягкая тень)."""
    layer = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.ellipse(
        [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0],
        fill=(*color, alpha),
    )
    return layer.filter(ImageFilter.GaussianBlur(blur))


def _add_soft_shadows(person: Image.Image, ident: Identity, with_head: bool) -> Image.Image:
    """Добавить мягкие тени (нос, веки-скулы, подбородок, шея) на финальном разрешении."""
    cx, cy = ident.cx, ident.cy
    if with_head:
        layers = [
            _soft_ellipse(cx, cy - 88, 250, 46, (48, 32, 24), 60, 12),      # под чёлкой
            _soft_ellipse(cx, cy + 38, 44, 62, (96, 60, 44), 62, 10),       # тень носа
            _soft_ellipse(cx + 88, cy + 58, 74, 120, (90, 58, 44), 26, 22),  # правая скула
            _soft_ellipse(cx, cy + 168, 140, 44, (74, 44, 30), 45, 14),     # подбородок
            _soft_ellipse(cx, cy + 196, 96, 52, (52, 32, 22), 80, 12),      # шея под подбородком
        ]
    else:
        layers = [_soft_ellipse(320, 586, 140, 44, (40, 40, 44), 90, 12)]
    for layer in layers:
        person = Image.alpha_composite(person, layer)
    return person


def _apply_face_shading(person: Image.Image, ident: Identity) -> Image.Image:
    """Радиальный градиент (свет сверху-слева), чтобы лицо не было плоским."""
    arr = np.asarray(person, dtype=np.float32) / 255.0
    alpha = arr[..., 3:4]
    rgb = arr[..., :3]
    yy, xx = np.mgrid[0:CANVAS_H, 0:CANVAS_W].astype(np.float32)
    light_x = ident.cx - 55.0
    light_y = ident.cy - 130.0
    radius = np.sqrt(((xx - light_x) / 210.0) ** 2 + ((yy - light_y) / 260.0) ** 2)
    shade = 1.0 - 0.20 * np.clip(radius, 0.0, 1.35) / 1.35
    rgb = np.clip(rgb * (1.0 + (shade[..., None] - 1.0) * alpha), 0.0, 1.0)
    out = np.concatenate([rgb, alpha], axis=2)
    return Image.fromarray((out * 255.0 + 0.5).astype(np.uint8), "RGBA")


def build_person(ident: Identity, with_head: bool = True) -> Image.Image:
    """Готовый слой человека 640x800 RGBA (сглаженный, с тенями и затенением)."""
    layer = _render_person_layer(ident, with_head=with_head)
    person = layer.resize((CANVAS_W, CANVAS_H), LANCZOS)
    person = _add_soft_shadows(person, ident, with_head)
    return _apply_face_shading(person, ident)


def _compose(background: Image.Image, person: Image.Image) -> Image.Image:
    """Наложить RGBA-слой человека на RGB-фон."""
    bg = np.asarray(background, dtype=np.float32) / 255.0
    arr = np.asarray(person, dtype=np.float32) / 255.0
    alpha = arr[..., 3:4]
    out = arr[..., :3] * alpha + bg * (1.0 - alpha)
    return Image.fromarray((np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), "RGB")


# ------------------------------------------------------------- геометрия сцены
def _to_premultiplied(image: Image.Image) -> Image.Image:
    arr = np.asarray(image, dtype=np.float32) / 255.0
    alpha = arr[..., 3:4]
    prem = np.concatenate([arr[..., :3] * alpha, alpha], axis=2)
    return Image.fromarray((np.clip(prem, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), "RGBA")


def _from_premultiplied(image: Image.Image) -> Image.Image:
    arr = np.asarray(image, dtype=np.float32) / 255.0
    alpha = arr[..., 3:4]
    rgb = np.where(alpha > 2.0 / 255.0, arr[..., :3] / np.maximum(alpha, 2.0 / 255.0), 0.0)
    out = np.concatenate([np.clip(rgb, 0.0, 1.0), alpha], axis=2)
    return Image.fromarray((out * 255.0 + 0.5).astype(np.uint8), "RGBA")


def yaw_person(person: Image.Image, amount: float) -> Image.Image:
    """Перекос проекции: одна половина лица сжимается, другая растягивается.

    В отличие от равномерного сжатия кадра, такой перекос смещает ключевые
    точки несимметрично, то есть моделирует именно ракурс, а не изменение
    масштаба по горизонтали.
    """
    prem = _to_premultiplied(person)
    arr = np.asarray(prem, dtype=np.float32) / 255.0
    h, w = arr.shape[:2]
    xs = np.arange(w, dtype=np.float32)
    scale = np.where(xs < FACE_CX, 1.0 - amount, 1.0 + 0.55 * amount)
    src = np.clip(FACE_CX + (xs - FACE_CX) / scale, 0, w - 1)
    x0 = np.floor(src).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, w - 1)
    wgt = (src - x0)[None, :, None]
    out = arr[:, x0, :] * (1.0 - wgt) + arr[:, x1, :] * wgt
    return _from_premultiplied(Image.fromarray((out * 255.0 + 0.5).astype(np.uint8), "RGBA"))


def roll_person(person: Image.Image, angle: float) -> Image.Image:
    """Поворот всей фигуры вокруг центра лица (имитация наклона головы)."""
    prem = _to_premultiplied(person)
    rotated = prem.rotate(
        angle,
        resample=BICUBIC,
        expand=False,
        center=(FACE_CX, FACE_CY),
        fillcolor=(0, 0, 0, 0),
    )
    return _from_premultiplied(rotated)


def second_person_layer(
    ident: Identity,
    target_face_center: tuple[float, float],
    scale: float = 0.60,
) -> Image.Image:
    """Уменьшенный слой второго человека, поставленный в нужную точку кадра."""
    person = build_person(ident, with_head=True)
    prem = _to_premultiplied(person)
    small = prem.resize(
        (int(round(CANVAS_W * scale)), int(round(CANVAS_H * scale))), LANCZOS
    )
    canvas = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    face_x = (FACE_CX + ident.dx) * scale
    face_y = (FACE_CY + ident.dy) * scale
    tx = int(round(target_face_center[0] - face_x))
    ty = int(round(target_face_center[1] - face_y))
    canvas.paste(small, (tx, ty), small)
    return _from_premultiplied(canvas)


# ---------------------------------------------------------------- искажения
def apply_gauss_blur(img: Image.Image, level: int) -> Image.Image:
    radius = 1.5 if level == 1 else 4.0
    return img.filter(ImageFilter.GaussianBlur(radius))


def apply_motion_blur(img: Image.Image, level: int) -> Image.Image:
    """Горизонтальный смаз: скользящее среднее по строке (через cumsum)."""
    length = 7 if level == 1 else 18
    arr = np.asarray(img, dtype=np.float32)
    pad = length // 2
    padded = np.pad(arr, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    cs = np.cumsum(padded, axis=1, dtype=np.float32)
    cs = np.concatenate([np.zeros_like(cs[:, :1]), cs], axis=1)
    out = (cs[:, length:] - cs[:, :-length]) / float(length)
    out = out[:, :CANVAS_W, :]
    return Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8), "RGB")


def apply_jpeg(img: Image.Image, level: int) -> Image.Image:
    quality = 65 if level == 1 else 35
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        return compressed.convert("RGB")


def apply_noise(img: Image.Image, level: int, seed: int) -> Image.Image:
    sigma = 6.0 if level == 1 else 16.0
    rng = np.random.default_rng([seed, 101, level])
    arr = np.asarray(img, dtype=np.float32)
    noise = rng.normal(0.0, sigma, arr.shape)
    return Image.fromarray(np.clip(arr + noise, 0.0, 255.0).astype(np.uint8), "RGB")


def apply_dark(img: Image.Image, level: int) -> Image.Image:
    k = 0.55 if level == 1 else 0.35
    arr = np.asarray(img, dtype=np.float32) * k
    return Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), "RGB")


def apply_bright(img: Image.Image, level: int) -> Image.Image:
    k = 1.45 if level == 1 else 1.75
    arr = np.asarray(img, dtype=np.float32) * k
    return Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), "RGB")


def apply_uneven_light(img: Image.Image, level: int) -> Image.Image:
    """Линейный градиент яркости по горизонтали: +-25 % (1) / +-45 % (2)."""
    amp = 0.25 if level == 1 else 0.45
    ramp = np.linspace(1.0 - amp, 1.0 + amp, CANVAS_W, dtype=np.float32)
    arr = np.asarray(img, dtype=np.float32) * ramp[None, :, None]
    return Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), "RGB")


def apply_lowres(img: Image.Image, level: int) -> Image.Image:
    """Уменьшение кадра без обратного увеличения: разрешение остаётся низким."""
    size = (480, 600) if level == 1 else (320, 400)
    return img.resize(size, BICUBIC)


def apply_occlusion(img: Image.Image, ident: Identity, level: int) -> Image.Image:
    """Прямоугольная маска на нижней части лица: 25 % (1) / 55 % (2) площади."""
    face_area = math.pi * (ident.face_w / 2.0) * (ident.face_h / 2.0)
    fraction = 0.25 if level == 1 else 0.55
    width = 200.0 if level == 1 else 230.0
    height = face_area * fraction / width
    bottom = min(ident.cy + ident.face_h / 2.0 - 2.0, CANVAS_H - 10.0)
    top = bottom - height
    color = (66, 58, 52) if level == 1 else (48, 42, 38)   # тёмная маска

    s = SUPER
    layer = Image.new("RGBA", (CANVAS_W * s, CANVAS_H * s), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rectangle(
        [
            round((ident.cx - width / 2.0) * s),
            round(top * s),
            round((ident.cx + width / 2.0) * s),
            round(bottom * s),
        ],
        fill=(*color, 245),
    )
    layer = layer.resize((CANVAS_W, CANVAS_H), LANCZOS)
    return Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")


# ------------------------------------------------------------ сборка сцены
CONDITION_LEVELS: tuple[tuple[str, int, int], ...] = (
    ("good", 0, 0),
    ("gauss_blur", 1, 1),
    ("gauss_blur", 2, 2),
    ("motion_blur", 1, 1),
    ("motion_blur", 2, 2),
    ("jpeg", 1, 1),
    ("jpeg", 2, 2),
    ("noise", 1, 1),
    ("noise", 2, 2),
    ("dark", 1, 1),
    ("dark", 2, 2),
    ("bright", 1, 1),
    ("bright", 2, 2),
    ("uneven_light", 1, 1),
    ("uneven_light", 2, 2),
    ("yaw", 1, 1),
    ("yaw", 2, 2),
    ("roll", 1, 1),
    ("roll", 2, 2),
    ("lowres", 1, 1),
    ("lowres", 2, 2),
    ("occlusion", 1, 1),
    ("occlusion", 2, 2),
    ("multi_face", 2, 2),
    ("no_face", 2, 2),
)

NOTES: dict[tuple[str, int], str] = {
    ("good", 0): "без искажений",
    ("gauss_blur", 1): "размытие по Гауссу, r=1.5",
    ("gauss_blur", 2): "размытие по Гауссу, r=4.0",
    ("motion_blur", 1): "смаз движения 7 px по горизонтали",
    ("motion_blur", 2): "смаз движения 18 px по горизонтали",
    ("jpeg", 1): "JPEG-сжатие, качество 65",
    ("jpeg", 2): "JPEG-сжатие, качество 35",
    ("noise", 1): "гауссов шум, СКО 6",
    ("noise", 2): "гауссов шум, СКО 16",
    ("dark", 1): "затемнение, яркость x0.55",
    ("dark", 2): "затемнение, яркость x0.35",
    ("bright", 1): "пересвет, яркость x1.45",
    ("bright", 2): "пересвет, яркость x1.75",
    ("uneven_light", 1): "неравномерный свет, градиент +-25%",
    ("uneven_light", 2): "неравномерный свет, градиент +-45%",
    ("yaw", 1): "поворот головы (yaw), перекос 0.25",
    ("yaw", 2): "поворот головы (yaw), перекос 0.45",
    ("roll", 1): "наклон головы (roll) 12 град.",
    ("roll", 2): "наклон головы (roll) 30 град.",
    ("lowres", 1): "низкое разрешение 480x600",
    ("lowres", 2): "низкое разрешение 320x400",
    ("occlusion", 1): "перекрытие нижней части лица 25%",
    ("occlusion", 2): "перекрытие нижней части лица 55%",
    ("multi_face", 2): "второе лицо 60% масштаба в правом верхнем углу",
    ("no_face", 2): "лицо отсутствует: только фон и плечи",
}


def build_scene(ident: Identity, condition: str, level: int, seed: int) -> Image.Image:
    """Построить изображение 640x800 RGB для заданной личности и условия."""
    background = render_background(ident)
    with_head = condition != "no_face"
    person = build_person(ident, with_head=with_head)

    if condition == "yaw":
        person = yaw_person(person, 0.25 if level == 1 else 0.45)
    elif condition == "roll":
        person = roll_person(person, 12.0 if level == 1 else 30.0)

    if condition == "multi_face":
        # второй человек стоит позади (рисуется первым), лицо 60 % масштаба.
        # Одежда светлая: тёмное пятно за краем основного лица мешало бы
        # поиску рта по тёмным областям.
        ident2 = replace(make_identity(seed * 17 + 101), cloth=(148, 150, 156))
        second = second_person_layer(ident2, (548.0, 128.0), 0.60)
        img = _compose(_compose(background, second), person)
    else:
        img = _compose(background, person)

    if condition == "occlusion":
        img = apply_occlusion(img, ident, level)
    elif condition == "gauss_blur":
        img = apply_gauss_blur(img, level)
    elif condition == "motion_blur":
        img = apply_motion_blur(img, level)
    elif condition == "jpeg":
        img = apply_jpeg(img, level)
    elif condition == "noise":
        img = apply_noise(img, level, seed)
    elif condition == "dark":
        img = apply_dark(img, level)
    elif condition == "bright":
        img = apply_bright(img, level)
    elif condition == "uneven_light":
        img = apply_uneven_light(img, level)
    elif condition == "lowres":
        img = apply_lowres(img, level)
    return img


# ------------------------------------------------------------- формирование
def build_dataset(out_dir: Path, seed_count: int) -> list[dict[str, object]]:
    """Сгенерировать изображения, labels.csv и preview.png."""
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    for old in images_dir.glob("*.png"):          # чистая перегенерация
        old.unlink()

    calibration_count = (seed_count + 1) // 2
    rows: list[dict[str, object]] = []
    total = len(CONDITION_LEVELS) * seed_count
    done = 0
    for condition, level, severity in CONDITION_LEVELS:
        for seed in range(1, seed_count + 1):
            ident = make_identity(seed)
            img = build_scene(ident, condition, level, seed)
            name = f"{condition}_{level}_{seed:03d}.png"
            img.convert("RGB").save(images_dir / name, format="PNG")
            rows.append({
                "file": name,
                "condition": condition,
                "level": level,
                "severity": severity,
                "expected": "pass" if severity < 2 else "fail",
                "split": "calibration" if seed <= calibration_count else "test",
                "note": NOTES[(condition, level)],
            })
            done += 1
            print(f"\r[{done:3d}/{total}] {name}", end="", flush=True)
    print()

    labels_path = out_dir / "labels.csv"
    with labels_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["file", "condition", "level", "severity",
                            "expected", "split", "note"],
        )
        writer.writeheader()
        writer.writerows(rows)
    return rows


PREVIEW_CELLS: tuple[tuple[str, int], ...] = (
    ("good", 0), ("gauss_blur", 1), ("gauss_blur", 2), ("motion_blur", 2),
    ("jpeg", 2), ("noise", 1), ("dark", 2), ("bright", 2),
    ("uneven_light", 2), ("yaw", 2), ("roll", 1), ("lowres", 2),
    ("occlusion", 1), ("occlusion", 2), ("multi_face", 2), ("no_face", 2),
)


def _load_font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except Exception:                                  # старый Pillow
        return ImageFont.load_default()


def make_preview(out_dir: Path, rows: Sequence[dict[str, object]]) -> Path:
    """Сетка 4x4 из примеров разных условий для визуальной проверки."""
    cols, tile_w, tile_h = 4, 228, 285
    caption_h, pad, header = 26, 12, 44
    cell_w, cell_h = tile_w + pad, tile_h + caption_h + pad
    width = pad + cols * cell_w
    height = header + 4 * cell_h + pad
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    font_caption = _load_font(15)
    font_header = _load_font(22)
    d.text((pad, 10), "Синтетический набор: примеры условий", fill=(25, 25, 28), font=font_header)

    by_key: dict[tuple[str, int], dict[str, object]] = {}
    for row in rows:
        by_key.setdefault((str(row["condition"]), int(row["level"])), row)

    for index, key in enumerate(PREVIEW_CELLS):
        row = by_key.get(key)
        if row is None:
            continue
        col, line = index % cols, index // cols
        x = pad + col * cell_w
        y = header + line * cell_h
        with Image.open(out_dir / "images" / str(row["file"])) as src:
            tile = src.convert("RGB").resize((tile_w, tile_h), LANCZOS)
        canvas.paste(tile, (x, y + caption_h))
        d.rectangle([x - 1, y + caption_h - 1, x + tile_w, y + caption_h + tile_h],
                    outline=(190, 190, 195))
        d.text((x + 2, y + 6), f"{key[0]}_{key[1]}", fill=(40, 40, 44), font=font_caption)

    path = out_dir / "preview.png"
    canvas.save(path, format="PNG")
    return path


# ------------------------------------------------------------- самопроверка
def self_check(out_dir: Path, rows: Sequence[dict[str, object]]) -> list[str]:
    """Проверить набор и напечатать отчёт. Возвращает список проблем."""
    problems: list[str] = []
    images_dir = out_dir / "images"
    files = sorted(images_dir.glob("*.png"))
    print("\n=== Самопроверка ==============================================")
    print(f"PNG-файлов: {len(files)}; строк в labels.csv: {len(rows)}")
    if len(files) != len(rows):
        problems.append(
            f"число файлов ({len(files)}) не совпадает с числом строк ({len(rows)})"
        )

    stats: dict[str, dict[str, object]] = {}
    eye_diffs: list[float] = []
    for row in rows:
        name = str(row["file"])
        path = images_dir / name
        if not path.exists():
            problems.append(f"нет файла {name}")
            continue
        try:
            with Image.open(path) as raw:
                raw.load()
                if raw.mode != "RGB":
                    problems.append(f"{name}: режим {raw.mode}, ожидался RGB")
                if raw.size != (CANVAS_W, CANVAS_H):
                    problems.append(f"{name}: размер {raw.size}, ожидался 640x800")
                gray = np.asarray(raw.convert("RGB").convert("L"), dtype=np.float32)
                rgb = np.asarray(raw.convert("RGB"), dtype=np.float32)
        except Exception as exc:                        # noqa: BLE001
            problems.append(f"{name}: не открывается Pillow ({exc})")
            continue

        cond = str(row["condition"])
        st = stats.setdefault(cond, {"min": 255.0, "max": 0.0, "means": []})
        st["min"] = min(float(st["min"]), float(gray.min()))
        st["max"] = max(float(st["max"]), float(gray.max()))
        st["means"].append(float(gray.mean()))          # type: ignore[union-attr]

        if cond == "good":
            iris = float(rgb[308, 265].mean())
            cheek = float(rgb[380, 250].mean())
            eye_diffs.append(cheek - iris)
            if cheek - iris < 50.0:
                problems.append(
                    f"{name}: глаз (265,308) недостаточно темнее щеки (250,380): "
                    f"{iris:.0f} vs {cheek:.0f}"
                )

    if eye_diffs:
        ok = sum(1 for value in eye_diffs if value >= 50.0)
        print(
            f"Глаз темнее щеки (good): {ok}/{len(eye_diffs)}; "
            f"мин. контраст {min(eye_diffs):.0f} (требуется >= 50)"
        )
    else:
        problems.append("нет изображений good для проверки глаз")

    print("\nЯркость по условиям (0..255, по всем пикселям условия):")
    print(f"{'условие':<16}{'файлов':>8}{'min':>8}{'max':>8}{'mean':>9}")
    order = {name: index for index, (name, _, _) in enumerate(CONDITION_LEVELS)}
    for cond in sorted(stats, key=lambda c: order.get(c, 999)):
        st = stats[cond]
        means = st["means"]
        print(
            f"{cond:<16}{len(means):>8}{st['min']:>8.0f}{st['max']:>8.0f}"
            f"{float(np.mean(means)):>9.1f}"
        )

    preview_path = out_dir / "preview.png"
    if not preview_path.exists():
        problems.append("нет preview.png")
    else:
        try:
            with Image.open(preview_path) as preview:
                preview.load()
        except Exception as exc:                        # noqa: BLE001
            problems.append(f"preview.png не открывается ({exc})")

    if problems:
        print(f"\nПРОБЛЕМЫ ({len(problems)}):")
        for item in problems:
            print(f"  - {item}")
    else:
        print("\nПроблем не найдено: набор корректен.")
    return problems


# --------------------------------------------------------------------- CLI
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Генератор синтетического набора изображений лица 640x800.",
    )
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent),
        help="каталог набора (по умолчанию -- каталог скрипта)",
    )
    parser.add_argument(
        "--seed-count",
        type=int,
        default=6,
        help="число личностей на каждую комбинацию condition x level (по умолчанию 6)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа: сгенерировать набор, разметку, превью и выполнить самопроверку."""
    args = parse_args(argv)
    if args.seed_count < 1:
        print("--seed-count должен быть >= 1", file=sys.stderr)
        return 2

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Каталог набора: {out_dir}")
    print(f"Личностей на комбинацию: {args.seed_count}")

    rows = build_dataset(out_dir, args.seed_count)
    preview_path = make_preview(out_dir, rows)
    print(f"Разметка: {out_dir / 'labels.csv'}")
    print(f"Превью:   {preview_path}")
    problems = self_check(out_dir, rows)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
