"""Test the animal detector on a folder of still images, with and without Zero-DCE.

Run from the project root:
    python scripts\test_animal_images.py
    python scripts\test_animal_images.py --folder test_images --conf 0.25
    python scripts\test_animal_images.py --classes 15,16,17,18,19,20,21   # wider animal set

Side-by-side results (left = original, right = Zero-DCE enhanced) go to results/animal_test/.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.vision.animal_detector import AnimalDetector
from src.vision.enhance import LowLightEnhancer

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def draw(img_bgr, hazards):
    out = img_bgr.copy()
    for h in hazards:
        x1, y1, x2, y2 = h.box
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 165, 255), 2)
        cv2.putText(out, f"{h.extra.get('label', 'animal')} {h.conf:.2f}", (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
    return out


def to_height(img, height=480):
    s = height / img.shape[0]
    return cv2.resize(img, (max(1, int(img.shape[1] * s)), height))


def summarise(hazards):
    if not hazards:
        return "0"
    return f"{len(hazards)} (best {max(h.conf for h in hazards):.2f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="test_images")
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--classes", default=None, help="comma-separated COCO ids, e.g. 15,16,17,18,19,20")
    ap.add_argument("--weights", default="yolov8n.pt")
    a = ap.parse_args()

    classes = [int(c) for c in a.classes.split(",")] if a.classes else None
    det = AnimalDetector(weights=a.weights, conf=a.conf, classes=classes)
    enh = LowLightEnhancer()
    out_dir = Path("results/animal_test")
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in Path(a.folder).iterdir() if p.is_file())
    print(f"{'image':22s} {'original':16s} {'enhanced':16s}")
    totals = {"orig": 0, "enh": 0, "n": 0}
    for p in files:
        if p.suffix.lower() not in EXTS:
            print(f"{p.name:22s} SKIPPED (no usable image extension - rename it, e.g. cownight.jpg)")
            continue
        try:
            pil = Image.open(p).convert("RGB")
        except Exception as e:
            print(f"{p.name:22s} SKIPPED ({e})")
            continue
        raw = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        lit = cv2.cvtColor(np.asarray(enh.enhance(pil)), cv2.COLOR_RGB2BGR)

        h_raw, h_enh = det.detect(raw), det.detect(lit)
        print(f"{p.name:22s} {summarise(h_raw):16s} {summarise(h_enh):16s}")
        totals["orig"] += bool(h_raw)
        totals["enh"] += bool(h_enh)
        totals["n"] += 1

        side = np.hstack([to_height(draw(raw, h_raw)), to_height(draw(lit, h_enh))])
        cv2.imwrite(str(out_dir / f"{p.stem}_compare.jpg"), side)

    print(f"\nImages with at least one animal found: original {totals['orig']}/{totals['n']}, "
          f"enhanced {totals['enh']}/{totals['n']}")
    print(f"Side-by-side images saved in {out_dir}")


if __name__ == "__main__":
    main()
