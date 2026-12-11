"""Quick check of the animal and stopped-vehicle detectors on a video.

Run from the project root:
    python scripts/try_hazards.py path\to\video.mp4 10
The number is ego speed in m/s (omit it for a fixed camera).
Annotated frames with hazards are saved to results/hazard_try/.
"""
import sys
from pathlib import Path

import cv2

from src.vision.animal_detector import AnimalDetector
from src.vision.stopped_vehicle import StoppedVehicleDetector

COLORS = {"animal": (0, 165, 255), "stopped_vehicle": (0, 0, 255)}

video = sys.argv[1]
ego = float(sys.argv[2]) if len(sys.argv) > 2 else None
out_dir = Path("results/hazard_try")
out_dir.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(video)
assert cap.isOpened(), f"Could not open {video}"
fps = cap.get(cv2.CAP_PROP_FPS) or 30
step = max(1, round(fps / 5))          # analyse about 5 frames per second
animals, vehicles = AnimalDetector(), StoppedVehicleDetector()

idx, saved = 0, 0
while True:
    if idx % step:                      # skip frames cheaply
        if not cap.grab():
            break
        idx += 1
        continue
    ok, frame = cap.read()
    if not ok:
        break
    t = idx / fps
    found = animals.detect(frame) + vehicles.process(frame, t, ego_speed=ego)
    for h in found:
        print(f"{t:6.1f}s  {h.type:16s} conf={h.conf:.2f}  severity={h.severity:.2f}  {h.extra}")
        x1, y1, x2, y2 = h.box
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS[h.type], 2)
        cv2.putText(frame, f"{h.type} {h.severity:.2f}", (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[h.type], 2)
    if found:
        cv2.imwrite(str(out_dir / f"t{t:07.2f}s.jpg"), frame)
        saved += 1
    idx += 1
cap.release()
print(f"Done. {saved} frames with hazards saved to {out_dir}")
