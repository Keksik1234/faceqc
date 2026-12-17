# -*- coding: utf-8 -*-
"""Нормирование показателей, агрегирование и принятие решения."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

OK, WARN, FAIL, UNKNOWN = "ok", "warn", "fail", "unknown"
STATUS_TEXT = {OK: "в норме", WARN: "предупреждение", FAIL: "нарушено", UNKNOWN: "не измерено"}


def _clip01(x: float) -> float:
    return 0.0 if x < 0 else (1.0 if x > 1 else x)


def normalize(value: Optional[float], rule: Dict[str, Any]) -> Tuple[Optional[float], str]:
    """Возвращает (оценка 0..100, статус)."""
    if value is None:
        return None, UNKNOWN
    kind = rule.get("kind", "min")
    if kind == "equals":
        target = rule.get("value", 1)
        return (100.0, OK) if value == target else (0.0, FAIL)
    if kind == "min":
        fail, pas = float(rule["fail"]), float(rule["pass"])
        if value < fail:
            return 0.0, FAIL
        if value < pas:
            q = _clip01((value - fail) / max(1e-9, pas - fail)) * 100.0
            return q, WARN
        span = max(1e-9, pas)
        return float(min(100.0, 70.0 + 30.0 * _clip01((value - pas) / span))), OK
    if kind == "max":
        fail, pas = float(rule["fail"]), float(rule["pass"])
        if value > fail:
            return 0.0, FAIL
        if value > pas:
            q = _clip01((fail - value) / max(1e-9, fail - pas)) * 100.0
            return q, WARN
        return float(min(100.0, 70.0 + 30.0 * _clip01((pas - value) / max(1e-9, pas)))), OK
    if kind == "range":
        lo, hi, tol = float(rule["lo"]), float(rule["hi"]), float(rule.get("tol", 0.1))
        dist = 0.0 if lo <= value <= hi else (lo - value if value < lo else value - hi)
        if dist <= 0:
            return 100.0, OK
        if dist >= tol:
            return 0.0, FAIL
        return float((1.0 - dist / tol) * 100.0), WARN
    raise ValueError(f"неизвестный тип правила: {kind}")


def rule_text(rule: Dict[str, Any]) -> str:
    kind = rule.get("kind", "min")
    if kind == "equals":
        return f"= {rule.get('value', 1)}"
    if kind == "min":
        return f"≥ {rule['pass']:g}"
    if kind == "max":
        return f"≤ {rule['pass']:g}"
    return f"{rule['lo']:g}–{rule['hi']:g}"


def geometric_mean(items: List[Tuple[float, float]]) -> float:
    """Взвешенное геометрическое среднее по парам (оценка, вес)."""
    num, den = 0.0, 0.0
    for q, w in items:
        if w <= 0:
            continue
        num += w * math.log(max(q, 1.0))
        den += w
    if den == 0:
        return 0.0
    return float(math.exp(num / den))


def decide(items: List[Dict[str, Any]], profile: Dict[str, Any]) -> Dict[str, Any]:
    """Формирует вердикт по результатам оценки частных показателей."""
    weighted = [(it["score"], it["weight"]) for it in items
                if it["score"] is not None and it["weight"] > 0]
    iqs = geometric_mean(weighted)

    # показатель с нулевым весом считается справочным и на решение не влияет
    measured = [it for it in items if it["weight"] > 0]
    failed = [it for it in measured if it["status"] == FAIL]
    unknown = [it for it in measured if it["status"] == UNKNOWN and it["critical"]]

    if failed or unknown:
        verdict = FAIL
    elif iqs < float(profile.get("iqs_fail", 0)):
        verdict = FAIL
    elif iqs < float(profile.get("iqs_warn", 100)):
        verdict = WARN
    else:
        verdict = WARN if any(it["status"] == WARN for it in measured) else "pass"
    return {"verdict": verdict, "iqs": round(iqs, 1)}
