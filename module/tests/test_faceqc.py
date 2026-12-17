# -*- coding: utf-8 -*-
"""Модульные проверки расчётного ядра.

Запуск: python tests/test_faceqc.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from faceqc import config, scoring  # noqa: E402
from faceqc.detect import skin_mask, to_ycbcr  # noqa: E402
from faceqc.metrics import _blockiness, _directional_sharpness  # noqa: E402

PASSED = []


def check(name, condition):
    if not condition:
        raise AssertionError(name)
    PASSED.append(name)


def test_normalize_min():
    rule = {"kind": "min", "fail": 60, "pass": 90}
    q, st = scoring.normalize(95, rule)
    check("норма: значение выше порога нормы даёт статус ok", st == scoring.OK and q >= 70)
    q, st = scoring.normalize(40, rule)
    check("отказ: значение ниже порога отказа даёт статус fail", st == scoring.FAIL and q == 0)
    q, st = scoring.normalize(75, rule)
    check("переходная зона даёт статус warn", st == scoring.WARN)


def test_normalize_max():
    rule = {"kind": "max", "fail": 0.30, "pass": 0.10}
    check("max: превышение порога отказа", scoring.normalize(0.5, rule)[1] == scoring.FAIL)
    check("max: значение ниже нормы", scoring.normalize(0.02, rule)[1] == scoring.OK)


def test_normalize_range():
    rule = {"kind": "range", "lo": 0.24, "hi": 0.85, "tol": 0.08}
    check("range: внутри интервала", scoring.normalize(0.5, rule)[1] == scoring.OK)
    check("range: выход за допуск", scoring.normalize(0.10, rule)[1] == scoring.FAIL)


def test_geometric_mean():
    values = [(100, 1), (1, 1)]
    am = (values[0][0] + values[1][0]) / 2
    check("среднее геометрическое не выше арифметического",
          scoring.geometric_mean(values) <= am)
    check("единственный показатель возвращается как есть",
          abs(scoring.geometric_mean([(80, 2)]) - 80) < 1e-6)


def test_decide():
    profile = {"iqs_warn": 72, "iqs_fail": 55}
    items = [
        {"score": 100, "weight": 3, "status": scoring.OK, "critical": True},
        {"score": 100, "weight": 1, "status": scoring.OK, "critical": False},
    ]
    check("все показатели в норме — допуск", scoring.decide(items, profile)["verdict"] == "pass")
    items[1] = {"score": 0, "weight": 1, "status": scoring.FAIL, "critical": False}
    check("показатель за порогом отказа — отклонение",
          scoring.decide(items, profile)["verdict"] == scoring.FAIL)


def test_blockiness():
    rng = np.random.default_rng(0)
    smooth = np.full((64, 64), 0.5, dtype=np.float32)
    check("однородное изображение не имеет блочности", _blockiness(smooth) == 0.0)
    cols = (np.arange(64) // 8) % 2
    blocks = np.tile(cols.astype(np.float32) * 0.2 + 0.4, (64, 1))
    check("блочная структура обнаруживается", _blockiness(blocks.astype(np.float32)) > 0.2)


def test_sharpness():
    rng = np.random.default_rng(1)
    sharp = rng.random((64, 64)).astype(np.float32)
    blurred = np.full((64, 64), 0.5, dtype=np.float32)
    check("резкий шаблон резче однородного поля",
          _directional_sharpness(sharp) > _directional_sharpness(blurred))


def test_skin():
    skin = np.zeros((10, 10, 3), dtype=np.float32)
    skin[..., 0], skin[..., 1], skin[..., 2] = 0.88, 0.68, 0.55
    check("телесный цвет попадает в маску", skin_mask(skin).mean() > 0.9)
    grey = np.full((10, 10, 3), 0.84, dtype=np.float32)
    check("нейтральный серый не попадает в маску", skin_mask(grey).mean() == 0.0)


def test_profiles():
    reg = config.get_profile("registration")
    check("профиль регистрации содержит пороги", "ied" in reg["metrics"])
    check("порог нормы выше порога отказа для IED",
          reg["metrics"]["ied"]["pass"] > reg["metrics"]["ied"]["fail"])


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"пройдено проверок: {len(PASSED)}")
    for p in PASSED:
        print("  ok:", p)


if __name__ == "__main__":
    main()
