# -*- coding: utf-8 -*-
"""Обнаружение лица, ключевых точек и оценка ракурса.

По умолчанию используется YuNet. Режим FACEQC_LEGACY=1 воспроизводит
исходный эксперимент с сегментацией кожи.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

BBox = Tuple[int, int, int, int]
Point = Tuple[float, float]


@dataclass
class Face:
    """Обнаруженное лицо и его ключевые точки."""

    bbox: BBox
    area: float
    fill: float
    skin_ratio: float
    left_eye: Optional[Point] = None
    right_eye: Optional[Point] = None
    mouth: Optional[Point] = None
    nose: Optional[Point] = None

    @property
    def width(self) -> float:
        return float(self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return float(self.bbox[3] - self.bbox[1])

    @property
    def inter_eye(self) -> Optional[float]:
        if self.left_eye is None or self.right_eye is None:
            return None
        return float(np.hypot(self.right_eye[0] - self.left_eye[0],
                              self.right_eye[1] - self.left_eye[1]))

    @property
    def roll(self) -> Optional[float]:
        if self.left_eye is None or self.right_eye is None:
            return None
        dx = self.right_eye[0] - self.left_eye[0]
        dy = self.right_eye[1] - self.left_eye[1]
        return float(np.degrees(np.arctan2(dy, dx)))


# --------------------------------------------------------------------- базовое
def to_ycbcr(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = rgb.astype(np.float32)
    if rgb.max() <= 1.5:           # вход в шкале 0..1
        rgb = rgb * 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return y, cb, cr


def skin_mask(rgb: np.ndarray, smooth: int = 5) -> np.ndarray:
    """Маска пикселей телесного цвета (пороги по Cb/Cr и яркости).

    Перед пороговой обработкой выполняется сглаживание: оно подавляет влияние
    шума и артефактов сжатия на границы области кожи.
    """
    y, cb, cr = to_ycbcr(rgb)
    if smooth > 1:
        y, cb, cr = _box_blur(y, smooth), _box_blur(cb, smooth), _box_blur(cr, smooth)
    mask = (cb >= 77) & (cb <= 130) & (cr >= 133) & (cr <= 178) & (y >= 18) & (y <= 252)
    return mask


def _runs(row: np.ndarray) -> List[Tuple[int, int]]:
    """Непрерывные участки True в строке: список (start, end_inclusive)."""
    if not row.any():
        return []
    padded = np.concatenate(([False], row, [False]))
    d = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def label_components(mask: np.ndarray):
    """Маркировка связных областей (8-связность) построчным алгоритмом.

    Возвращает список словарей: area, bbox, sum_x, sum_y.
    """
    h, w = mask.shape
    parent: List[int] = []

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    runs: List[List[Tuple[int, int, int]]] = []   # (label, start, end) по строкам
    prev: List[Tuple[int, int]] = []
    prev_labels: List[int] = []

    for y in range(h):
        cur = _runs(mask[y])
        labels: List[int] = []
        for (s, e) in cur:
            label = -1
            for (ps, pe), plab in zip(prev, prev_labels):
                if ps - 1 <= e and s - 1 <= pe:      # пересечение с зазором 1 (8-связность)
                    if label == -1:
                        label = find(plab)
                    else:
                        union(label, plab)
            if label == -1:
                label = len(parent)
                parent.append(label)
            labels.append(label)
        runs.append([(lab, s, e) for (s, e), lab in zip(cur, labels)])
        prev, prev_labels = cur, labels

    stats = {}
    for y, row in enumerate(runs):
        for lab, s, e in row:
            root = find(lab)
            length = e - s + 1
            d = stats.setdefault(root, {"area": 0.0, "x0": s, "x1": e, "y0": y, "y1": y})
            d["area"] += length
            d["x0"] = min(d["x0"], s)
            d["x1"] = max(d["x1"], e)
            d["y0"] = min(d["y0"], y)
            d["y1"] = max(d["y1"], y)
    out = []
    for v in stats.values():
        wbox = v["x1"] - v["x0"] + 1
        hbox = v["y1"] - v["y0"] + 1
        out.append({
            "area": v["area"],
            "bbox": (int(v["x0"]), int(v["y0"]), int(v["x1"]), int(v["y1"])),
            "fill": v["area"] / float(wbox * hbox),
        })
    return out


def _ellipse_mask(shape, bbox: BBox, shrink: float = 0.0) -> np.ndarray:
    h, w = shape
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    rx, ry = (x1 - x0) / 2.0 * (1 - shrink), (y1 - y0) / 2.0 * (1 - shrink)
    yy, xx = np.mgrid[0:h, 0:w]
    return (((xx - cx) / max(rx, 1)) ** 2 + ((yy - cy) / max(ry, 1)) ** 2) <= 1.0


def _box_blur(a: np.ndarray, k: int = 9) -> np.ndarray:
    k = max(1, int(k) | 1)
    pad = k // 2
    p = np.pad(a, pad, mode="edge")
    c = np.cumsum(np.cumsum(p, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    s = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    return s / float(k * k)


def _darkest_point(region: np.ndarray, blur_k: int = 9) -> Optional[Tuple[int, int, float]]:
    """Точка с минимальной локальной яркостью: (x, y, значение)."""
    if region.size == 0:
        return None
    sm = _box_blur(region.astype(np.float32), blur_k)
    idx = int(np.argmin(sm))
    y, x = divmod(idx, sm.shape[1])
    return x, y, float(sm[y, x])


def _refine(gray: np.ndarray, cx: int, cy: int, radius: int, thresh: float) -> Point:
    """Центр масс тёмных пикселей в окне вокруг точки."""
    h, w = gray.shape
    x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
    y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
    win = gray[y0:y1, x0:x1]
    if win.size == 0:
        return float(cx), float(cy)
    m = win <= thresh
    if m.sum() < 4:
        return float(cx), float(cy)
    ys, xs = np.nonzero(m)
    return float(x0 + xs.mean()), float(y0 + ys.mean())



def _refine_head_bbox(mask: np.ndarray, bbox: BBox) -> Optional[BBox]:
    """Уточняет рамку головы: отсекает шею по профилю ширины области.

    Для эллипса ширина превышает половину максимальной на участке примерно
    0,87 высоты, поэтому высота восстанавливается делением длины участка
    на 0,866.
    """
    x0, y0, x1, y1 = bbox
    rows = []
    for y in range(y0, y1 + 1):
        idx = np.flatnonzero(mask[y, x0:x1 + 1])
        if idx.size:
            rows.append((y, int(idx[0]) + x0, int(idx[-1]) + x0))
    if not rows:
        return None
    max_w = max(b - a + 1 for _, a, b in rows)
    keep = [(y, a, b) for y, a, b in rows if (b - a + 1) >= 0.5 * max_w]
    if len(keep) < 4:
        return None
    ny0, ny1 = keep[0][0], keep[-1][0]
    nx0 = min(a for _, a, _ in keep)
    nx1 = max(b for _, _, b in keep)
    cx = (nx0 + nx1) / 2.0
    cy = (ny0 + ny1) / 2.0
    head_h = (ny1 - ny0) / 0.866
    if head_h < 0.5 * max(1, ny1 - ny0):
        return None
    h, w = mask.shape
    bx0 = int(max(0, cx - max_w / 2.0))
    bx1 = int(min(w - 1, cx + max_w / 2.0))
    by0 = int(max(0, cy - head_h / 2.0))
    by1 = int(min(h - 1, cy + head_h / 2.0))
    if bx1 - bx0 < 20 or by1 - by0 < 20:
        return None
    return bx0, by0, bx1, by1


# ------------------------------------------------------- резервный путь: глаза
def _dark_blobs(gray: np.ndarray, k: float = 0.60) -> list:
    """Компактные тёмные пятна: кандидаты в зрачки/глазные впадины."""
    h, w = gray.shape
    thr = float(np.median(gray)) * k
    out = []
    for c in label_components(gray < thr):
        x0, y0, x1, y1 = c["bbox"]
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        frac = c["area"] / float(h * w)
        if not (0.0003 <= frac <= 0.02):
            continue
        if not (0.3 <= bw / bh <= 3.5):
            continue
        out.append({"cx": (x0 + x1) / 2.0, "cy": (y0 + y1) / 2.0,
                    "w": bw, "h": bh, "area": c["area"]})
    return out


def _eye_faces(gray: np.ndarray, skin: np.ndarray, w: int, h: int,
               min_skin: float = 0.62) -> List[Face]:
    """Лицо по паре глаз: пропорции, положение в кадре, проверка кожей."""
    blobs = _dark_blobs(gray)
    out: List[Face] = []
    for i in range(len(blobs)):
        for j in range(i + 1, len(blobs)):
            a, b = blobs[i], blobs[j]
            dy = abs(a["cy"] - b["cy"])
            d = abs(a["cx"] - b["cx"])
            if not (0.07 * w <= d <= 0.40 * w):
                continue
            if dy > 0.06 * h:
                continue
            if not (0.35 <= a["area"] / max(1.0, b["area"]) <= 2.8):
                continue
            ey = (a["cy"] + b["cy"]) / 2.0
            if not (0.10 * h <= ey <= 0.55 * h):
                continue
            cx = (a["cx"] + b["cx"]) / 2.0
            fw, fh = 2.6 * d, 3.3 * d
            x0, x1 = cx - fw / 2.0, cx + fw / 2.0
            y0, y1 = ey - 0.42 * fh, ey + 0.58 * fh
            if x0 < -0.06 * w or x1 > 1.06 * w or y0 < -0.06 * h or y1 > 1.06 * h:
                continue
            if not (0.60 <= (x1 - x0) / (y1 - y0) <= 0.92):
                continue
            area_frac = (x1 - x0) * (y1 - y0) / float(w * h)
            if not (0.06 <= area_frac <= 0.65):
                continue
            box = (max(0, int(x0)), max(0, int(y0)),
                   min(w - 1, int(x1)), min(h - 1, int(y1)))
            ell = _ellipse_mask((h, w), box, shrink=0.05)
            if ell.sum() < 1:
                continue
            ratio = float((skin & ell).sum()) / float(ell.sum())
            if ratio < min_skin:
                continue
            face = Face(bbox=box, area=float((box[2] - box[0]) * (box[3] - box[1])),
                        fill=1.0, skin_ratio=ratio)
            _locate_features(face, gray, (h, w))
            # проверка геометрии по найденным точкам
            if face.inter_eye is not None:
                sep = face.inter_eye / max(1.0, face.width)
                if not (0.18 <= sep <= 0.85):
                    continue
            out.append(face)
    out.sort(key=lambda f: (f.skin_ratio, f.area), reverse=True)
    return out[:3]



def detect_legacy(rgb: np.ndarray, min_area_ratio: float = 0.012) -> List[Face]:
    """Поиск лиц: сегментация кожи, связные области, отбор по форме, ключевые точки."""
    h, w = rgb.shape[:2]
    mask = skin_mask(rgb)
    comps = label_components(mask)
    gray = to_ycbcr(rgb)[0]
    faces: List[Face] = []

    for c in comps:
        if c["area"] < min_area_ratio * h * w:
            continue
        if c["fill"] < 0.45:
            continue
        # рамка головы уточняется до отбора: шея и плечи искажают пропорции
        head = _refine_head_bbox(mask, c["bbox"])
        if head is None:
            continue
        hw, hh = head[2] - head[0] + 1, head[3] - head[1] + 1
        if hw < 30 or hh < 30:
            continue
        aspect = hw / float(hh)
        if not (0.50 <= aspect <= 1.05):
            continue
        if head[0] <= 1 or head[2] >= w - 2:
            continue
        ell = _ellipse_mask((h, w), head, shrink=0.02)
        skin_ratio = float((mask & ell).sum()) / max(1.0, float(ell.sum()))
        if skin_ratio < 0.35:          # область не похожа на лицо
            continue
        faces.append(Face(bbox=head, area=float(c["area"]), fill=float(c["fill"]),
                          skin_ratio=skin_ratio))

    if not faces:
        # резервный путь: пара глаз + проверка кожей
        faces = _eye_faces(gray, mask, w, h)

    faces.sort(key=lambda f: f.area, reverse=True)
    if faces:
        # отбрасываем области, заметно меньшие главного лица (фрагменты, пятна)
        limit = 0.30 * faces[0].area
        faces = [f for f in faces if f.area >= limit]

    for f in faces:
        _locate_features(f, gray, rgb.shape)

    unique: List[Face] = []
    for f in faces:
        overlap = False
        for u in unique:
            ix = max(0, min(f.bbox[2], u.bbox[2]) - max(f.bbox[0], u.bbox[0]))
            iy = max(0, min(f.bbox[3], u.bbox[3]) - max(f.bbox[1], u.bbox[1]))
            if ix * iy > 0.5 * min(f.width * f.height, u.width * u.height):
                overlap = True
                break
        if not overlap:
            unique.append(f)
    return unique


def _locate_features(face: Face, gray: np.ndarray, shape) -> None:
    """Поиск глаз и рта по тёмным областям внутри рамки лица."""
    x0, y0, x1, y1 = face.bbox
    fw, fh = x1 - x0, y1 - y0
    if fw < 30 or fh < 30:
        return

    # --- глаза: полоса 22..55 % высоты лица
    ey0 = y0 + int(0.33 * fh)
    ey1 = y0 + int(0.66 * fh)
    band = gray[ey0:ey1, x0:x1]
    if band.size == 0:
        return
    mid = band.shape[1] // 2
    left_region, right_region = band[:, :mid], band[:, mid:]
    lp = _darkest_point(left_region, blur_k=max(3, int(fw * 0.05) | 1))
    rp = _darkest_point(right_region, blur_k=max(3, int(fw * 0.05) | 1))
    if lp and rp:
        lx, ly = x0 + lp[0], ey0 + lp[1]
        rx, ry = x0 + mid + rp[0], ey0 + rp[1]
        thr_l = float(gray[max(0, ly - 6):ly + 7, max(0, lx - 6):lx + 7].mean())
        thr_r = float(gray[max(0, ry - 6):ry + 7, max(0, rx - 6):rx + 7].mean())
        lx, ly = _refine(gray, int(lx), int(ly), max(6, int(fw * 0.09)), thr_l * 1.05)
        rx, ry = _refine(gray, int(rx), int(ry), max(6, int(fw * 0.09)), thr_r * 1.05)
        sep = abs(rx - lx)
        if 0.18 * fw <= sep <= 0.85 * fw and abs(ry - ly) <= 0.22 * fh:
            face.left_eye, face.right_eye = (lx, ly), (rx, ry)

    # --- рот: полоса 60..92 % высоты лица
    my0 = y0 + int(0.60 * fh)
    my1 = y0 + int(0.92 * fh)
    mouth_band = gray[my0:my1, x0:x1]
    if mouth_band.size:
        mp = _darkest_point(mouth_band, blur_k=max(5, int(fw * 0.12) | 1))
        if mp:
            face.mouth = (float(x0 + mp[0]), float(my0 + mp[1]))
            face.nose = (float((x0 + x1) / 2.0), float(y0 + 0.45 * fh))

def detect_faces(rgb, min_area_ratio=0.012):
    """YuNet, координаты в исходном кадре. Старый режим для повторения опытов."""
    import os
    from pathlib import Path
    if os.getenv("FACEQC_LEGACY") == "1":
        return detect_legacy(rgb, min_area_ratio)
    import cv2
    h,w = rgb.shape[:2]
    scale = min(1., 960/max(h,w))
    W,H = max(1,round(w*scale)), max(1,round(h*scale))
    frame = cv2.resize((rgb[:,:,::-1]*255).astype(np.uint8),(W,H))
    frame = cv2.copyMakeBorder(frame,0,(-H)%32,0,(-W)%32,cv2.BORDER_CONSTANT)
    model = np.frombuffer(Path(__file__).with_name("yunet.onnx").read_bytes(), np.uint8)
    net = cv2.FaceDetectorYN.create("onnx", model, np.empty(0,np.uint8),frame.shape[1::-1],0.75,0.3)
    _, rows = net.detect(frame)
    faces = []
    if rows is None:
        return faces
    for row in rows:
        x,y,a,b,*points = (row[:-1]/scale).tolist()
        box = max(0,round(x)),max(0,round(y)),min(w,round(x+a)),min(h,round(y+b))
        if box[2]<=box[0] or box[3]<=box[1]:
            continue
        l,r,n,u,v = zip(points[::2],points[1::2])
        mouth = tuple((i+j)/2 for i,j in zip(u,v))
        ratio = float(skin_mask(rgb[box[1]:box[3],box[0]:box[2]]).mean())
        faces.append(Face(box,a*b,1.,ratio,l,r,mouth,n))
    return sorted(faces,key=lambda f:-f.area)
