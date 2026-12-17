# -*- coding: utf-8 -*-
"""Формирование отчёта о качестве изображения лица."""
from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

import numpy as np

from . import config, metrics as M, scoring
from .detect import detect_faces

VERDICT_TEXT = {"pass": "ДОПУЩЕНО", "warn": "ДОПУЩЕНО С ПРЕДУПРЕЖДЕНИЕМ", "fail": "ОТКЛОНЕНО"}

RECOMMENDATIONS = {
    "faces": "В кадре должно быть ровно одно лицо; уберите посторонних из кадра.",
    "ied": "Приблизьтесь к камере: лицо должно занимать большую часть кадра.",
    "face_share": "Измените дистанцию до камеры, чтобы лицо занимало 35–75 % высоты кадра.",
    "margin": "Сместите лицо к центру кадра, чтобы не обрезать подбородок и макушку.",
    "yaw": "Повернитесь к камере анфас, не отворачивайтесь в сторону.",
    "pitch": "Держите голову прямо, не наклоняйте её вверх или вниз.",
    "roll": "Выровняйте голову, чтобы линия глаз была горизонтальной.",
    "sharpness": "Зафиксируйте камеру и нажмите кнопку плавно: кадр смазан или расфокусирован.",
    "brightness": "Увеличьте или уменьшите освещённость: кадр слишком тёмный или пересвеченный.",
    "contrast": "Устраните засветку объектива или недостаток света: контраст слишком низкий.",
    "overexposure": "Уберите прямой свет в лицо: часть лица пересвечена.",
    "underexposure": "Добавьте освещение: часть лица в тени.",
    "uniformity": "Выровняйте освещение: одна сторона лица освещена заметно сильнее другой.",
    "dynamic_range": "Измените освещение: изображение занимает слишком узкий диапазон яркостей.",
    "noise": "Уменьшите уровень шума: съёмка при слабом свете даёт зернистость.",
    "occlusion": "Уберите предметы, закрывающие лицо: маску, руки, волосы, головной убор.",
    "eyes_open": "Откройте глаза и не моргайте в момент съёмки.",
    "mouth_open": "Закройте рот: выражение лица должно быть нейтральным.",
    "blockiness": "Повысьте качество сжатия: на изображении видны артефакты JPEG.",
    "background": "Смените фон на однородный: пёстрый фон мешает обработке.",
}


def _fmt(value: Optional[float], unit: str) -> str:
    if value is None:
        return "—"
    if unit in ("пикс.", "шт."):
        return f"{value:.0f}"
    if unit == "град.":
        return f"{value:.1f}"
    if unit == "бит":
        return f"{value:.2f}"
    return f"{value:.3f}".replace(".", ",")


def evaluate(rgb: np.ndarray, profile: Optional[Dict[str, Any]] = None,
             measure_time: bool = True) -> Dict[str, Any]:
    """Полный цикл оценки: обнаружение, показатели, решение, отчёт."""
    profile = profile or config.get_profile("registration")
    t0 = time.perf_counter()
    faces = detect_faces(rgb)
    values = M.compute_metrics(rgb, faces)
    elapsed = (time.perf_counter() - t0) if measure_time else None

    items: List[Dict[str, Any]] = []
    for key, (name, unit) in M.METRIC_META.items():
        rule = profile["metrics"].get(key)
        if not rule:
            continue
        value = values.get(key)
        if value is None:
            score, status = None, scoring.UNKNOWN
        else:
            score, status = scoring.normalize(float(value), rule)
        items.append({
            "key": key,
            "name": name,
            "unit": unit,
            "value": None if value is None else float(value),
            "value_text": _fmt(None if value is None else float(value), unit),
            "rule": rule,
            "threshold_text": scoring.rule_text(rule),
            "score": score,
            "status": status,
            "critical": bool(rule.get("critical", False)),
            "weight": float(rule.get("weight", 1)),
        })

    decision = scoring.decide(items, profile)
    significant = [it for it in items if it["weight"] > 0]
    reasons = [it["name"] + ": " + it["value_text"] + " при требовании " + it["threshold_text"]
               for it in significant if it["status"] in (scoring.FAIL,)]
    warnings = [it["name"] + ": " + it["value_text"] + " (рекомендуется " + it["threshold_text"] + ")"
                for it in significant if it["status"] == scoring.WARN]
    unknown = [it["name"] for it in items if it["status"] == scoring.UNKNOWN]
    recs: List[str] = []
    for it in significant:
        if it["status"] in (scoring.FAIL, scoring.WARN):
            r = RECOMMENDATIONS.get(it["key"])
            if r and r not in recs:
                recs.append(r)

    return {
        "verdict": decision["verdict"],
        "verdict_text": VERDICT_TEXT[decision["verdict"]],
        "iqs": decision["iqs"],
        "profile": profile.get("name", "профиль"),
        "faces": int(values.get("faces") or 0),
        "items": items,
        "reasons": reasons,
        "warnings": warnings,
        "unknown": unknown,
        "recommendations": recs,
        "time_ms": None if elapsed is None else round(elapsed * 1000.0, 1),
    }


def to_json(report: Dict[str, Any], image_path: str = "") -> str:
    payload = {
        "image": image_path,
        "profile": report["profile"],
        "verdict": report["verdict"],
        "verdict_text": report["verdict_text"],
        "iqs": report["iqs"],
        "faces": report["faces"],
        "time_ms": report["time_ms"],
        "metrics": [
            {"key": it["key"], "name": it["name"], "unit": it["unit"],
             "value": it["value"], "threshold": it["threshold_text"],
             "score": None if it["score"] is None else round(it["score"], 1),
             "status": it["status"], "critical": it["critical"]}
            for it in report["items"]
        ],
        "reasons": report["reasons"],
        "recommendations": report["recommendations"],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


CSV_HEADER = ["file", "verdict", "iqs", "faces", "time_ms"] + [key for key in M.METRIC_META if key != "faces"]


def to_csv_row(report: Dict[str, Any], image_path: str) -> List[str]:
    row = [image_path, report["verdict"], f"{report['iqs']:.1f}", str(report["faces"]),
           "" if report["time_ms"] is None else f"{report['time_ms']:.0f}"]
    by_key = {it["key"]: it for it in report["items"]}
    for key in CSV_HEADER[5:]:
        it = by_key.get(key)
        if it is None or it["value"] is None:
            row.append("")
        else:
            row.append(f"{it['value']:.4f}")
    return row
