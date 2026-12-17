# -*- coding: utf-8 -*-
"""Интерфейс командной строки модуля контроля качества."""
from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from faceqc import CSV_HEADER, evaluate, get_profile, load_image, save_result, to_csv_row, to_json


def check_one(path: str, profile_code: str, out_json: str = "", out_img: str = "") -> dict:
    rgb = load_image(path)
    report = evaluate(rgb, get_profile(profile_code))
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            f.write(to_json(report, path))
    if out_img:
        from faceqc.detect import detect_faces
        faces = detect_faces(rgb)
        save_result(out_img, rgb, report, faces[0] if faces else None)
    return report


def check_dir(folder: str, profile_code: str, out_csv: str) -> None:
    profile = get_profile(profile_code)
    files = sorted(f for f in os.listdir(folder)
                   if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")))
    rows = []
    for name in files:
        path = os.path.join(folder, name)
        report = evaluate(load_image(path), profile)
        rows.append(to_csv_row(report, name))
        print(f"{name:<32} {report['verdict']:<6} ИОК={report['iqs']:5.1f} "
              f"{(report['time_ms'] or 0):6.1f} мс")
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(CSV_HEADER)
        w.writerows(rows)
    print(f"\nобработано {len(rows)} изображений, результат: {out_csv}")


def main() -> None:
    p = argparse.ArgumentParser(description="Контроль качества изображения лица")
    p.add_argument("image", nargs="?", help="путь к изображению")
    p.add_argument("--dir", help="каталог с изображениями для пакетной обработки")
    p.add_argument("--profile", default="registration",
                   help="профиль требований: registration, verification, preview")
    p.add_argument("--json", default="", help="файл отчёта JSON")
    p.add_argument("--annotated", default="", help="файл изображения с разметкой")
    p.add_argument("--csv", default="", help="файл сводной таблицы при пакетной обработке")
    args = p.parse_args()

    if args.dir:
        check_dir(args.dir, args.profile, args.csv or "results.csv")
        return
    if not args.image:
        p.error("укажите изображение или каталог (--dir)")

    report = check_one(args.image, args.profile, args.json, args.annotated)
    print(f"{os.path.basename(args.image)}: {report['verdict_text']} "
          f"(ИОК {report['iqs']:.1f}, {report['time_ms']:.0f} мс)")
    for it in report["items"]:
        mark = {"ok": "  ", "warn": "! ", "fail": "x ", "unknown": "? "}[it["status"]]
        print(f"  {mark}{it['name']:<38} {it['value_text']:>10}   требование {it['threshold_text']}")
    for r in report["reasons"]:
        print("  причина:", r)
    for r in report["recommendations"]:
        print("  рекомендация:", r)


if __name__ == "__main__":
    main()
