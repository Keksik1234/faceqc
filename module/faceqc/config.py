# -*- coding: utf-8 -*-
"""Профили требований к качеству изображения лица."""
from __future__ import annotations

import copy
import json
import os
from typing import Any, Dict

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROFILE_DIR = os.path.join(BASE_DIR, "profiles")

# Базовый набор правил: пороги откалиброваны по калибровочной части набора
# (см. раздел 3.4 расчётно-пояснительной записки).
RULES: Dict[str, Dict[str, Any]] = {
    "faces":      {"kind": "equals", "value": 1, "weight": 3, "critical": True},
    "ied":        {"kind": "min", "fail": 65, "pass": 90, "weight": 3, "critical": True},
    "face_share": {"kind": "range", "lo": 0.35, "hi": 0.75, "tol": 0.15, "weight": 2, "critical": False},
    "margin":     {"kind": "min", "fail": 0.05, "pass": 0.12, "weight": 1, "critical": False},
    "yaw":        {"kind": "max", "fail": 18, "pass": 12, "weight": 3, "critical": True},
    "pitch":      {"kind": "max", "fail": 20, "pass": 12, "weight": 2, "critical": False},
    "roll":       {"kind": "max", "fail": 20, "pass": 12, "weight": 2, "critical": False},
    "sharpness":  {"kind": "min", "fail": 0.03, "pass": 0.20, "weight": 3, "critical": True},
    "brightness": {"kind": "range", "lo": 0.24, "hi": 0.85, "tol": 0.08, "weight": 2, "critical": True},
    "contrast":   {"kind": "min", "fail": 0.02, "pass": 0.05, "weight": 2, "critical": False},
    "overexposure":   {"kind": "max", "fail": 0.025, "pass": 0.008, "weight": 2, "critical": False},
    "underexposure":  {"kind": "max", "fail": 0.10, "pass": 0.02, "weight": 1, "critical": False},
    "uniformity": {"kind": "max", "fail": 1.13, "pass": 1.10, "weight": 2, "critical": False},
    "dynamic_range":  {"kind": "min", "fail": 1.2, "pass": 2.0, "weight": 1, "critical": False},
    "noise":      {"kind": "max", "fail": 0.15, "pass": 0.05, "weight": 2, "critical": False},
    "occlusion":  {"kind": "max", "fail": 0.40, "pass": 0.15, "weight": 3, "critical": True},
    "eyes_open":  {"kind": "min", "fail": 0.20, "pass": 0.40, "weight": 0, "critical": False},
    "mouth_open": {"kind": "max", "fail": 0.45, "pass": 0.25, "weight": 0, "critical": False},
    "blockiness": {"kind": "max", "fail": 0.30, "pass": 0.15, "weight": 2, "critical": False},
    "background": {"kind": "max", "fail": 0.90, "pass": 0.45, "weight": 1, "critical": False},
}

DEFAULT_PROFILES: Dict[str, Dict[str, Any]] = {
    "registration": {
        "name": "Регистрация",
        "description": "Эталонное изображение для базы: наиболее строгие требования",
        "iqs_warn": 72.0,
        "iqs_fail": 55.0,
        "metrics": RULES,
    },
    "verification": {
        "name": "Верификация",
        "description": "Запросное изображение: допускаются умеренные отклонения",
        "iqs_warn": 62.0,
        "iqs_fail": 42.0,
        "metrics": {
            **RULES,
            "ied": {"kind": "min", "fail": 45, "pass": 75, "weight": 3, "critical": True},
            "yaw": {"kind": "max", "fail": 26, "pass": 18, "weight": 3, "critical": True},
            "sharpness": {"kind": "min", "fail": 8, "pass": 30, "weight": 3, "critical": True},
            "occlusion": {"kind": "max", "fail": 0.45, "pass": 0.20, "weight": 3, "critical": True},
        },
    },
    "preview": {
        "name": "Предпросмотр",
        "description": "Режим реального времени: только грубые проверки",
        "iqs_warn": 50.0,
        "iqs_fail": 30.0,
        "metrics": {
            "faces": RULES["faces"],
            "ied": {"kind": "min", "fail": 40, "pass": 60, "weight": 3, "critical": True},
            "yaw": {"kind": "max", "fail": 35, "pass": 20, "weight": 2, "critical": True},
            "brightness": {"kind": "range", "lo": 0.15, "hi": 0.95, "tol": 0.30,
                           "weight": 2, "critical": True},
            "sharpness": {"kind": "min", "fail": 0.04, "pass": 0.12, "weight": 2, "critical": False},
            "occlusion": {"kind": "max", "fail": 0.55, "pass": 0.30, "weight": 2, "critical": True},
        },
    },
}


def list_profiles() -> Dict[str, Dict[str, Any]]:
    return copy.deepcopy(DEFAULT_PROFILES)


def get_profile(code: str = "registration") -> Dict[str, Any]:
    profiles = list_profiles()
    if code in profiles:
        return profiles[code]
    # поиск по файлам профилей
    path = os.path.join(PROFILE_DIR, code + ".json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    raise KeyError(f"неизвестный профиль: {code}")


def save_profile(profile: Dict[str, Any], code: str) -> str:
    os.makedirs(PROFILE_DIR, exist_ok=True)
    path = os.path.join(PROFILE_DIR, code + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=2)
    return path
