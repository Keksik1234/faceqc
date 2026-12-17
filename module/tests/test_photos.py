"""Интеграционная проверка YuNet на контрольных фото."""
import sys
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "module"))
from faceqc import load_image, evaluate, get_profile


def test_photos():
    def read(name):
        return load_image(root / "datasets" / "photos" / (name + ".jpg"))

    profile = get_profile("preview")
    for name in ("Hopper", "Collins"):
        before = evaluate(read(name), profile)
        after = evaluate(read(name + "_blur"), profile)
        assert before["faces"] == after["faces"] == 1
        assert before["verdict"] != "fail" and after["verdict"] == "fail"
        assert after["iqs"] < before["iqs"]
    for frame, count in [(np.zeros_like(read("Hopper")), 0),
                         (np.hstack([read("Hopper"), read("Collins")]), 2)]:
        result = evaluate(frame, profile)
        assert result["faces"] == count and result["verdict"] == "fail"
    print("OK: photos, blur, zero and two faces")


if __name__ == "__main__":
    test_photos()
