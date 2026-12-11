r"""Merge downloaded speed-bump datasets (YOLO format) into ONE single-class dataset.

Run from the project root, listing every unzipped dataset folder:
    python scripts\merge_speedbump.py data\raw\indian_road_humps data\raw\mendeley_kaggle
Options:
    --out data\speedbump     output folder (default)
    --overwrite              delete the output folder first if it already exists

What it does
  * keeps only classes whose names contain "bump", "hump" or "breaker" (marked and unmarked
    both become the single class 0 = speed_bump); other classes (vehicle, person ...) are dropped
  * converts polygon labels (segmentation exports) to boxes
  * skips images that have no speed-bump box left (they may hide unlabelled bumps)
  * understands both layouts: train/images + train/labels (Roboflow) and images/train + labels/train
  * writes sources.csv (which dataset and original class each image came from), so you can later
    report accuracy separately for marked and unmarked bumps
"""
import argparse
import csv
import random
import re
import shutil
from pathlib import Path

import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
KEEP = re.compile(r"bump|hump|breaker", re.I)
SPLITS = {"train": "train", "training": "train", "valid": "val", "val": "val",
          "validation": "val", "test": "test"}


def load_names(root: Path):
    for y in [root / "data.yaml", *sorted(root.glob("*.yaml"))]:
        if y.exists():
            names = yaml.safe_load(y.read_text(encoding="utf-8")).get("names")
            if isinstance(names, dict):
                return {int(k): str(v) for k, v in names.items()}
            if isinstance(names, list):
                return {i: str(n) for i, n in enumerate(names)}
    raise SystemExit(f"No data.yaml with class names found in {root}")


def to_box(vals):
    """4 numbers = already cx cy w h; 6+ even numbers = polygon -> bounding box."""
    if len(vals) == 4:
        cx, cy, w, h = vals
    elif len(vals) >= 6 and len(vals) % 2 == 0:
        xs, ys = vals[0::2], vals[1::2]
        x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
        cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    else:
        return None
    w, h = min(max(w, 0.0), 1.0), min(max(h, 0.0), 1.0)
    cx, cy = min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0)
    return (cx, cy, w, h) if w > 0.002 and h > 0.002 else None


def split_dirs(root: Path):
    """Yield (split, images_dir, labels_dir) for either folder layout."""
    for p in sorted(root.iterdir()):
        if p.is_dir() and p.name.lower() in SPLITS:
            if (p / "images").is_dir():
                yield SPLITS[p.name.lower()], p / "images", p / "labels"
    for p in sorted((root / "images").iterdir()) if (root / "images").is_dir() else []:
        if p.is_dir() and p.name.lower() in SPLITS:
            yield SPLITS[p.name.lower()], p, root / "labels" / p.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--out", default="data/speedbump")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        if not a.overwrite:
            raise SystemExit(f"{out} already exists and is not empty. Use --overwrite to rebuild it.")
        shutil.rmtree(out)
    items = {"train": [], "val": [], "test": []}     # (src_img, lines, dataset, classes)
    random.seed(0)

    for d in a.datasets:
        root = Path(d)
        names = load_names(root)
        keep_ids = {i for i, n in names.items() if KEEP.search(n)}
        print(f"\n{root.name}: classes = {list(names.values())}")
        if not keep_ids:
            print("  !! no class name contains bump/hump/breaker -> dataset skipped")
            continue
        print(f"  keeping: {[names[i] for i in sorted(keep_ids)]}")
        found = False
        for split, img_dir, lbl_dir in split_dirs(root):
            used = boxes = skipped = 0
            for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT):
                lbl = lbl_dir / (img.stem + ".txt")
                lines, cls_seen = [], set()
                if lbl.exists():
                    for line in lbl.read_text().splitlines():
                        tok = line.split()
                        if len(tok) < 5:
                            continue
                        cid = int(float(tok[0]))
                        if cid not in keep_ids:
                            continue
                        box = to_box([float(v) for v in tok[1:]])
                        if box:
                            lines.append("0 " + " ".join(f"{v:.6f}" for v in box))
                            cls_seen.add(names[cid])
                if lines:
                    items[split].append((img, lines, root.name, "|".join(sorted(cls_seen))))
                    used += 1
                    boxes += len(lines)
                else:
                    skipped += 1
            found = True
            print(f"  {split:5s}: {used} images, {boxes} boxes ({skipped} skipped, no speed-bump box)")
        if not found:
            print("  !! no train/valid/test folders found - check the folder layout")

    if not items["val"] and items["train"]:
        random.shuffle(items["train"])
        k = max(1, len(items["train"]) // 10)
        items["val"], items["train"] = items["train"][:k], items["train"][k:]
        print("\nNo validation images found anywhere: took 10% of train as validation.")

    rows = []
    for split, lst in items.items():
        if not lst:
            continue
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img, lines, ds, classes in lst:
            stem = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{ds}_{img.stem}")
            shutil.copy2(img, out / "images" / split / (stem + img.suffix.lower()))
            (out / "labels" / split / (stem + ".txt")).write_text("\n".join(lines) + "\n")
            rows.append([stem + img.suffix.lower(), split, ds, classes])

    if not rows:
        raise SystemExit("Nothing was merged. Check the dataset folders and class names above.")
    with open(out / "sources.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "split", "dataset", "original_classes"])
        w.writerows(rows)
    cfg = {"train": "images/train", "val": "images/val", "names": {0: "speed_bump"}}
    if items["test"]:
        cfg["test"] = "images/test"
    # no 'path:' key -> Ultralytics treats the folder holding this yaml as the dataset root
    (out / "speedbump.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    print("\nMerged:", {s: len(v) for s, v in items.items() if v})
    print(f"Wrote {out / 'speedbump.yaml'} and {out / 'sources.csv'}")


if __name__ == "__main__":
    main()
