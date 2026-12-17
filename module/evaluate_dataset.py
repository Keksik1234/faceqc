# -*- coding: utf-8 -*-
"""Апробация модуля на размеченном наборе изображений.

Запуск:
    python evaluate_dataset.py --labels ../datasets/labels.csv --out ../results
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from faceqc import CSV_HEADER, evaluate, get_profile, load_image, to_csv_row

ACCEPT = {"pass", "warn"}

def wilson(k: int, n: int, z: float = 1.96):
    """95 % доверительный интервал доли по методу Уилсона."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return max(0.0, (centre - half) * 100), min(100.0, (centre + half) * 100)




def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=r"..\datasets\labels.csv")
    ap.add_argument("--out", default=r"..\results")
    ap.add_argument("--profile", default="registration")
    ap.add_argument("--split", default="", help="calibration | test | (пусто — все)")
    args = ap.parse_args()

    with open(args.labels, encoding="utf-8") as f:
        head = f.readline()
        delim = ";" if ";" in head else ","
        f.seek(0)
        rows = list(csv.DictReader(f, delimiter=delim))
    if args.split:
        rows = [r for r in rows if r["split"] == args.split]

    profile = get_profile(args.profile)
    base = os.path.dirname(os.path.abspath(args.labels))
    os.makedirs(args.out, exist_ok=True)

    out_rows, records = [], []
    for r in rows:
        path = os.path.join(base, "images", r["file"])
        rgb = load_image(path)
        rep = evaluate(rgb, profile)
        out_rows.append(to_csv_row(rep, r["file"]))
        metrics = {it["key"]: it["value"] for it in rep["items"]}
        records.append({"file": r["file"], "condition": r["condition"], "level": r["level"],
                        "severity": int(r["severity"]), "expected": r["expected"],
                        "verdict": rep["verdict"], "iqs": rep["iqs"],
                        "time_ms": rep["time_ms"], **metrics})
        print(f"{r['file']:<34} ожид={r['expected']:<5} получ={rep['verdict']:<5} ИОК={rep['iqs']:5.1f}")

    with open(os.path.join(args.out, "results.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(CSV_HEADER)
        w.writerows(out_rows)
    with open(os.path.join(args.out, "records.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)

    # --- сводка
    tp = fp = tn = fn = 0
    for rec in records:
        accepted = rec["verdict"] in ACCEPT
        if rec["expected"] == "pass":
            tp += accepted
            fn += not accepted
        else:
            fp += accepted
            tn += not accepted
    total = len(records)
    acc = (tp + tn) / total * 100 if total else 0.0
    far = fp / max(1, fp + tn) * 100
    frr = fn / max(1, tp + fn) * 100
    times = [r["time_ms"] for r in records if r["time_ms"]]
    times_sorted = sorted(times)
    p95 = times_sorted[min(len(times_sorted) - 1, int(0.95 * len(times_sorted)))]

    print("\n=== сводка ===")
    print(f"изображений: {total}")
    print(f"верно принято: {tp}, ошибочно отклонено: {fn}")
    print(f"верно отклонено: {tn}, ошибочно принято: {fp}")
    print(f"точность решений: {acc:.1f} %")
    print(f"частота ошибочного принятия (FAR): {far:.1f} %")
    print(f"частота ошибочного отклонения (FRR): {frr:.1f} %")
    print(f"время: среднее {statistics.mean(times):.0f} мс, 95-й процентиль {p95:.0f} мс")

    by_cond = defaultdict(lambda: Counter())
    for rec in records:
        key = (rec["condition"], rec["severity"])
        by_cond[key][rec["verdict"]] += 1
    print("\n=== по условиям (severity: pass/warn/fail) ===")
    for key in sorted(by_cond):
        c = by_cond[key]
        print(f"{key[0]:<12} sev={key[1]}  pass={c['pass']:>2} warn={c['warn']:>2} fail={c['fail']:>2}")

    acc_lo, acc_hi = wilson(tp + tn, total)
    far_lo, far_hi = wilson(fp, fp + tn)
    frr_lo, frr_hi = wilson(fn, fn + tp)
    print(f"точность 95 % ДИ: {acc_lo:.1f}–{acc_hi:.1f} %")
    print(f"FAR 95 % ДИ: {far_lo:.1f}–{far_hi:.1f} %; FRR 95 % ДИ: {frr_lo:.1f}–{frr_hi:.1f} %")
    summary = {
        "total": total, "correct_accept": tp, "false_reject": fn,
        "correct_reject": tn, "false_accept": fp,
        "accuracy_percent": round(acc, 2), "far_percent": round(far, 2),
        "frr_percent": round(frr, 2),
        "accuracy_ci": [round(acc_lo, 1), round(acc_hi, 1)],
        "far_ci": [round(far_lo, 1), round(far_hi, 1)],
        "frr_ci": [round(frr_lo, 1), round(frr_hi, 1)],
        "time_mean_ms": round(statistics.mean(times), 1),
        "time_p95_ms": round(p95, 1),
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print("\nсохранено:", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
