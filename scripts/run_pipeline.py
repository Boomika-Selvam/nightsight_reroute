r"""Run the full vision pipeline (potholes, speed bumps, animals, stopped vehicles) on a video.

Run from the project root:
    python scripts\run_pipeline.py clip.mp4 --ego 10 --fps 5 --dce
Options:
    --ego 10      ego speed in m/s (leave out for a fixed camera)
    --fps 5       frames analysed per second (the vehicle tracker needs >= 5)
    --dce         apply Zero-DCE low-light enhancement first
    --no-depth    skip depth (flat severity 0.5) - much faster
    --out DIR     output folder (default results\pipeline_run)
Writes hazards.csv (every hazard, with severity and speed factor) and annotated frames.
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2

from src.vision.pipeline import VisionPipeline, draw_hazards, make_bgr_enhancer

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--ego", type=float, default=None)
ap.add_argument("--fps", type=float, default=5.0)
ap.add_argument("--dce", action="store_true")
ap.add_argument("--no-depth", action="store_true")
ap.add_argument("--out", default="results/pipeline_run")
a = ap.parse_args()

out = Path(a.out)
(out / "frames").mkdir(parents=True, exist_ok=True)
cap = cv2.VideoCapture(a.video)
assert cap.isOpened(), f"Could not open {a.video}"
fps = cap.get(cv2.CAP_PROP_FPS) or 30
step = max(1, round(fps / a.fps))
pipe = VisionPipeline(enhance=make_bgr_enhancer() if a.dce else None, use_depth=not a.no_depth)

counts, idx, last_saved = Counter(), 0, -1e9
with open(out / "hazards.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["t_s", "type", "conf", "severity", "speed_factor", "track_id", "x1", "y1", "x2", "y2", "extra"])
    while True:
        if idx % step:
            if not cap.grab():
                break
            idx += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        hazards = pipe.process(frame, t, ego_speed=a.ego)
        for h in hazards:
            counts[h.type] += 1
            w.writerow([f"{t:.2f}", h.type, f"{h.conf:.3f}", f"{h.severity:.3f}",
                        f"{h.speed_factor:.3f}", h.track_id, *h.box, h.extra])
            print(f"{t:6.1f}s  {h.type:16s} conf={h.conf:.2f} severity={h.severity:.2f}")
        if hazards and t - last_saved >= 1.0:
            cv2.imwrite(str(out / "frames" / f"t{t:07.2f}s.jpg"), draw_hazards(frame, hazards))
            last_saved = t
        idx += 1
cap.release()
print("\nHazard detections by type:", dict(counts) or "none")
print(f"Saved {out / 'hazards.csv'} and annotated frames in {out / 'frames'}")
