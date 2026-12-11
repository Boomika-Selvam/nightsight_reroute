r"""Why was the animal missed? Runs plain COCO YOLO with very low confidence on the frames where
the animal is visible, on the original and the Zero-DCE version, at two image sizes.

Run from the project root (note: python -m, no .py):
    python -m scripts.diagnose_animal test_clips\night_bump_01.mp4 --start 12 --end 18
Options:
    --start/--end   seconds where the animal is visible (default: whole clip)
    --fps 2         frames per second to test
    --sizes 640,1280   image sizes to try (bigger = better for small, far animals)
    --no-dce        skip the Zero-DCE variant
Prints one summary table and saves annotated frames to results\animal_diag\.
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

ANIMAL_IDS = set(range(14, 24))          # COCO: bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--start", type=float, default=0.0)
ap.add_argument("--end", type=float, default=1e9)
ap.add_argument("--fps", type=float, default=2.0)
ap.add_argument("--conf", type=float, default=0.05)
ap.add_argument("--sizes", default="640,1280")
ap.add_argument("--weights", default="yolov8n.pt")
ap.add_argument("--no-dce", action="store_true")
a = ap.parse_args()

model = YOLO(a.weights)
variants = {"original": None}
if not a.no_dce:
    from src.vision.pipeline import make_bgr_enhancer
    variants["zero-dce"] = make_bgr_enhancer()
sizes = [int(s) for s in a.sizes.split(",")]

cap = cv2.VideoCapture(a.video)
assert cap.isOpened(), f"Could not open {a.video}"
dur = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / (cap.get(cv2.CAP_PROP_FPS) or 30)
t, end = a.start, min(a.end, dur)
out = Path("results/animal_diag")
out.mkdir(parents=True, exist_ok=True)

stats = {}   # (variant, size) -> dict
n_frames = 0
while t <= end:
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
    ok, frame = cap.read()
    if not ok:
        break
    n_frames += 1
    H = frame.shape[0]
    for vname, enh in variants.items():
        img = enh(frame) if enh else frame
        for size in sizes:
            r = model.predict(img, imgsz=size, conf=a.conf, device="cpu", verbose=False)[0]
            s = stats.setdefault((vname, size), {"hit30": 0, "hit10": 0, "labels": Counter(), "best": 0.0, "heights": []})
            animals = [(int(c), float(p), b) for c, p, b in zip(r.boxes.cls.cpu().numpy(),
                       r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy()) if int(c) in ANIMAL_IDS]
            if any(p >= 0.30 for _, p, _ in animals):
                s["hit30"] += 1
            if any(p >= 0.10 for _, p, _ in animals):
                s["hit10"] += 1
            for c, p, b in animals:
                s["labels"][model.names[c]] += 1
                s["best"] = max(s["best"], p)
                s["heights"].append(100.0 * (b[3] - b[1]) / H)
            if animals:
                cv2.imwrite(str(out / f"t{t:06.2f}_{vname}_{size}.jpg"), r.plot())
    t += 1.0 / a.fps
cap.release()

print(f"\nFrames tested: {n_frames}  (conf floor {a.conf})")
print(f"{'variant':10s} {'size':>5s} {'frames>=0.30':>13s} {'frames>=0.10':>13s} {'best conf':>10s}  labels seen (animal classes only)")
for (vname, size), s in stats.items():
    labels = ", ".join(f"{k}:{v}" for k, v in s["labels"].most_common(4)) or "-"
    print(f"{vname:10s} {size:5d} {s['hit30']:13d} {s['hit10']:13d} {s['best']:10.2f}  {labels}")
hs = [h for s in stats.values() for h in s["heights"]]
if hs:
    print(f"\nTypical detected animal height: {sum(hs) / len(hs):.0f}% of the frame height")
print(f"Annotated frames with any animal detection are in {out}")
