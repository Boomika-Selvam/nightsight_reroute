r"""Draw the labels on 12 random training images and save one contact sheet, to check the boxes.

    python scripts\preview_labels.py                      # default: data\speedbump
    python scripts\preview_labels.py data\speedbump 20    # folder, number of images
Result: results\label_preview.jpg
"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np

root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/speedbump")
n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
imgs = sorted((root / "images" / "train").glob("*.*"))
random.seed(1)
tiles = []
for p in random.sample(imgs, min(n, len(imgs))):
    im = cv2.imread(str(p))
    if im is None:
        continue
    h, w = im.shape[:2]
    lab = root / "labels" / "train" / (p.stem + ".txt")
    for line in lab.read_text().splitlines():
        _, cx, cy, bw, bh = map(float, line.split()[:5])
        cv2.rectangle(im, (int((cx - bw / 2) * w), int((cy - bh / 2) * h)),
                      (int((cx + bw / 2) * w), int((cy + bh / 2) * h)), (0, 255, 255), 3)
    tile = cv2.resize(im, (320, 240))
    cv2.putText(tile, p.name[:30], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    tiles.append(tile)
cols = 4
while len(tiles) % cols:
    tiles.append(np.zeros((240, 320, 3), np.uint8))
rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
Path("results").mkdir(exist_ok=True)
cv2.imwrite("results/label_preview.jpg", np.vstack(rows))
print("Saved results/label_preview.jpg")
