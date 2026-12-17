# -*- coding: utf-8 -*-
"""Расчёт частных показателей качества изображения лица."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .detect import Face, detect_faces, skin_mask, to_ycbcr, _ellipse_mask

# ключ -> (название, единица измерения)
METRIC_META: Dict[str, Tuple[str, str]] = {
    "ied": ("Межзрачковое расстояние", "пикс."),
    "face_share": ("Доля кадра, занятая лицом", "доля"),
    "margin": ("Минимальный отступ до границы кадра", "доля высоты лица"),
    "yaw": ("Поворот головы (рыскание)", "град."),
    "pitch": ("Наклон головы (тангаж)", "град."),
    "roll": ("Наклон головы (крен)", "град."),
    "sharpness": ("Резкость", "усл. ед."),
    "brightness": ("Средняя яркость", "доля шкалы"),
    "contrast": ("Контраст", "доля шкалы"),
    "overexposure": ("Доля пересветов", "доля"),
    "underexposure": ("Доля недодержек", "доля"),
    "uniformity": ("Неравномерность освещения", "отношение"),
    "dynamic_range": ("Динамический диапазон", "бит"),
    "noise": ("Уровень шума", "доля шкалы"),
    "occlusion": ("Доля перекрытия лица", "доля"),
    "eyes_open": ("Раскрытие глаз", "коэф."),
    "mouth_open": ("Раскрытие рта", "коэф."),
    "blockiness": ("Артефакты сжатия", "доля"),
    "background": ("Неоднородность фона", "усл. ед."),
    "faces": ("Число лиц в кадре", "шт."),
}

DEFAULT_ASPECT = 0.75      # эталонное отношение ширины лица к высоте
FRONTAL_EYE_LEVEL = 0.48   # положение линии глаз по высоте лица во фронтальном ракурсе


def _directional_sharpness(gray: np.ndarray) -> float:
    """Минимум дисперсий вторых производных по осям.

    Смаз вдоль одной оси снижает вариацию только в этом направлении, поэтому
    минимум из двух дисперсий реагирует на направленное размытие, на которое
    обычная дисперсия лапласиана не реагирует.
    """
    gx = gray[:, :-2] - 2.0 * gray[:, 1:-1] + gray[:, 2:]
    gy = gray[:-2, :] - 2.0 * gray[1:-1, :] + gray[2:, :]
    return float(min(gx.var(), gy.var()) * 1000.0)


def _laplacian(gray: np.ndarray) -> np.ndarray:
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    g = np.pad(gray, 1, mode="edge")
    out = np.zeros_like(gray, dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            if k[dy, dx]:
                out += k[dy, dx] * g[dy:dy + gray.shape[0], dx:dx + gray.shape[1]]
    return out


def _entropy(gray: np.ndarray, bins: int = 64) -> float:
    hist, _ = np.histogram(gray, bins=bins, range=(0.0, 1.0))
    p = hist.astype(np.float64) / max(1, hist.sum())
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def _crop_face(img: np.ndarray, face: Face) -> np.ndarray:
    x0, y0, x1, y1 = face.bbox
    h, w = img.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1 + 1), min(h, y1 + 1)
    return img[y0:y1, x0:x1]


def _resize_gray(gray: np.ndarray, width: int = 256) -> np.ndarray:
    h, w = gray.shape
    if w == 0 or h == 0:
        return gray
    nh = max(1, int(round(h * width / float(w))))
    im = Image.fromarray((np.clip(gray, 0, 1) * 255).astype(np.uint8))
    im = im.resize((width, nh), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def _blockiness(gray: np.ndarray) -> float:
    """Оценка блочности JPEG: перепад на границах блоков 8×8 против внутренних."""
    g = gray
    if g.shape[1] < 17 or g.shape[0] < 17:
        return 0.0
    dx = np.abs(np.diff(g, axis=1))
    x = np.arange(dx.shape[1])
    on = dx[:, (x % 8) == 7]
    off = dx[:, (x % 8) != 7]
    if off.size == 0 or on.size == 0:
        return 0.0
    ratio = float(on.mean() / max(1e-6, off.mean()))
    return float(np.clip((ratio - 1.0) / 1.5, 0.0, 1.0))


def _noise_level(gray: np.ndarray, mask: np.ndarray) -> float:
    """СКО высокочастотной составляющей в однородных областях лица."""
    lap = _laplacian(gray)
    # маска «плоских» участков: низкий локальный градиент
    gx = np.abs(np.diff(gray, axis=1, append=gray[:, -1:]))
    gy = np.abs(np.diff(gray, axis=0, append=gray[-1:, :]))
    flat = (gx + gy) < 0.02
    m = flat & mask
    if m.sum() < 50:
        m = mask
    if m.sum() < 10:
        return 0.0
    # робастная оценка через медианное абсолютное отклонение
    v = np.abs(lap[m])
    mad = float(np.median(v)) * 1.4826
    return float(np.clip(mad / 0.25, 0.0, 1.0))


def _eye_openness(gray: np.ndarray, cx: float, cy: float, size: int) -> Optional[float]:
    h, w = gray.shape
    r = max(4, int(size))
    x0, x1 = max(0, int(cx) - r), min(w, int(cx) + r + 1)
    y0, y1 = max(0, int(cy) - r), min(h, int(cy) + r + 1)
    win = gray[y0:y1, x0:x1]
    if win.size < 16:
        return None
    thr = float(np.percentile(win, 25))
    m = win <= thr
    if m.sum() < 4:
        return None
    ys, _ = np.nonzero(m)
    extent = (ys.max() - ys.min() + 1) / float(win.shape[0])
    return float(np.clip(extent, 0.0, 1.0))


def _mouth_openness(gray: np.ndarray, cx: float, cy: float, size: int) -> Optional[float]:
    return _eye_openness(gray, cx, cy, size)


def compute_metrics(rgb: np.ndarray, faces: Optional[List[Face]] = None) -> Dict[str, object]:
    """Возвращает словарь показателей; значения None означают «не измерено»."""
    if faces is None:
        faces = detect_faces(rgb)

    h, w = rgb.shape[:2]
    gray = to_ycbcr(rgb)[0] / 255.0
    mask = skin_mask(rgb)
    result: Dict[str, object] = {k: None for k in METRIC_META}
    result["faces"] = len(faces)
    if not faces:
        # фон и блочность измеримы и без лица
        result["blockiness"] = _blockiness(gray)
        return result

    face = faces[0]
    x0, y0, x1, y1 = face.bbox
    fw, fh = max(1, x1 - x0), max(1, y1 - y0)
    ell = _ellipse_mask((h, w), face.bbox, shrink=0.05)
    roi = gray[max(0, y0):min(h, y1 + 1), max(0, x0):min(w, x1 + 1)]
    roi_ell = ell[max(0, y0):min(h, y1 + 1), max(0, x0):min(w, x1 + 1)]

    # --- геометрия
    if face.inter_eye:
        result["ied"] = float(face.inter_eye)
    else:
        # оценка по геометрии лица: межзрачковое расстояние ≈ 0,41 ширины головы
        result["ied"] = float(0.41 * fw)
    result["face_share"] = fh / float(h)
    result["margin"] = min(x0, y0, w - 1 - x1, h - 1 - y1) / float(fh)

    # ракурс: комбинация отклонения пропорций лица и асимметрии положения глаз
    aspect = fw / float(fh)
    yaw_aspect = abs((DEFAULT_ASPECT - aspect) / DEFAULT_ASPECT * 55.0)
    yaw_asym = 0.0
    if face.left_eye and face.right_eye:
        cx_face = (x0 + x1) / 2.0
        d_left = abs(cx_face - face.left_eye[0])
        d_right = abs(face.right_eye[0] - cx_face)
        if d_left + d_right > 1.0:
            yaw_asym = abs(d_left - d_right) / (d_left + d_right) * 50.0
    result["yaw"] = float(np.clip(max(yaw_aspect, yaw_asym), 0.0, 90.0))
    if face.left_eye and face.right_eye:
        eye_y = (face.left_eye[1] + face.right_eye[1]) / 2.0
        rel = (eye_y - y0) / float(fh)
        result["pitch"] = float(np.clip(abs(rel - FRONTAL_EYE_LEVEL) * 90.0, 0.0, 90.0))
        result["roll"] = float(np.clip(abs(face.roll or 0.0), 0.0, 90.0))

    # --- резкость и шум (по области лица, приведённой к фиксированной ширине)
    face_gray = gray[max(0, y0):min(h, y1 + 1), max(0, x0):min(w, x1 + 1)]
    if face_gray.size:
        norm = _resize_gray(face_gray, 256)
        result["sharpness"] = _directional_sharpness(norm)
        result["noise"] = _noise_level(norm, np.ones_like(norm, dtype=bool))

    # --- фотометрия (только внутри эллипса лица)
    if roi.size and roi_ell.any():
        vals = roi[roi_ell]
        result["brightness"] = float(vals.mean())
        result["contrast"] = float(vals.std())
        result["overexposure"] = float((vals >= 0.98).mean())
        result["underexposure"] = float((vals <= 0.05).mean())
        result["dynamic_range"] = _entropy(vals)
        masked = np.where(roi_ell, roi, np.nan)
        third = max(2, masked.shape[1] // 3)
        left = np.nanmean(masked[:, :third])
        right = np.nanmean(masked[:, -third:])
        if np.isfinite(left) and np.isfinite(right) and min(left, right) > 0:
            result["uniformity"] = float(max(left, right) / min(left, right))

    # --- перекрытия: доля несегментированных пикселей в области лица,
    # привязанной к линии глаз (устойчива к изменению рамки лица)
    if face.left_eye and face.right_eye and face.inter_eye:
        ied = float(face.inter_eye)
        cx = (face.left_eye[0] + face.right_eye[0]) / 2.0
        ey = (face.left_eye[1] + face.right_eye[1]) / 2.0
        # эллипс охватывает лоб, глаза, нос, рот и подбородок и не зависит
        # от рамки лица, которая при перекрытии сокращается
        cy = ey + 0.75 * ied
        rx, ry = 0.95 * ied, 1.35 * ied
        yy, xx = np.mgrid[0:h, 0:w]
        region_mask = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
        if region_mask.sum() > 200:
            skin_share = float((mask & region_mask).sum()) / float(region_mask.sum())
            result["occlusion"] = float(np.clip(1.0 - skin_share, 0.0, 1.0))
    if result["occlusion"] is None:
        ly0 = y0 + int(0.55 * fh)
        lower = mask[max(0, ly0):min(h, y1 + 1), max(0, x0 + int(0.15 * fw)):min(w, x0 + int(0.85 * fw))]
        if lower.size > 50:
            result["occlusion"] = float(np.clip(1.0 - lower.mean(), 0.0, 1.0))
    eo = []
    if face.left_eye:
        v = _eye_openness(gray, face.left_eye[0], face.left_eye[1], fw * 0.07)
        if v is not None:
            eo.append(v)
    if face.right_eye:
        v = _eye_openness(gray, face.right_eye[0], face.right_eye[1], fw * 0.07)
        if v is not None:
            eo.append(v)
    result["eyes_open"] = float(np.mean(eo)) if eo else None
    if face.mouth:
        result["mouth_open"] = _mouth_openness(gray, face.mouth[0], face.mouth[1], fw * 0.09)

    # --- артефакты и фон
    # блочность считается по всему кадру: сетка 8×8 JPEG привязана к кадру
    result["blockiness"] = _blockiness(gray)
    outside = ~ell
    if outside.any() and outside.sum() > 100:
        gx = np.abs(np.diff(gray, axis=1, append=gray[:, -1:]))
        gy = np.abs(np.diff(gray, axis=0, append=gray[-1:, :]))
        grad = (gx + gy)[outside]
        result["background"] = float(np.clip(grad.mean() * 20.0, 0.0, 1.0))
    return result


def load_image(path: str) -> np.ndarray:
    """Чтение изображения в массив float32 [0, 1], RGB."""
    from PIL import ImageOps
    im = ImageOps.exif_transpose(Image.open(path))
    im = im.convert("RGB")
    return np.asarray(im, dtype=np.float32) / 255.0
