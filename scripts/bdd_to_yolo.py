import json, random, shutil
from pathlib import Path

ROOT      = Path(__file__).resolve().parent.parent
IMG_DIR   = ROOT / "data" / "bdd10k_images"
LABEL_DIR = ROOT / "data" / "bdd10k_det_lables"
OUT       = ROOT / "data" / "hazard"

W, H = 1280, 720
CLASS_MAP = {                      # 0 is reserved for pothole (from MWPD)
    "pedestrian": 1,
    "car": 2, "truck": 2, "bus": 2,
    "motorcycle": 3, "bicycle": 3, "rider": 3,
}

def load_entries(folder):
    entries = []
    for f in sorted(folder.rglob("*.json")):
        d = json.load(open(f))
        entries.extend(d if isinstance(d, list) else [d])
    return entries

def get_objects(e):
    if e.get("labels"):
        return e["labels"]
    if e.get("frames"):
        return e["frames"][0].get("objects", [])
    return []

def convert(split):
    entries = load_entries(LABEL_DIR / split)
    night = [e for e in entries if (e.get("attributes") or {}).get("timeofday") == "night"]
    print(f"[{split}] entries={len(entries)}  night={len(night)}")
    if entries and not night:
        print("  WARNING: no 'timeofday' attribute found. It may live in data/bdd100k_labels_raw; tell me.")

    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    kept = missing_img = no_boxes = 0
    for e in night:
        name = e["name"] if Path(e["name"]).suffix else e["name"] + ".jpg"
        src = IMG_DIR / split / name
        if not src.exists():
            missing_img += 1
            continue
        lines = []
        for lb in get_objects(e):
            c = CLASS_MAP.get(str(lb.get("category", "")).lower())
            b = lb.get("box2d")
            if c is None or not b:
                continue
            xc = (b["x1"] + b["x2"]) / 2 / W
            yc = (b["y1"] + b["y2"]) / 2 / H
            w, h = (b["x2"] - b["x1"]) / W, (b["y2"] - b["y1"]) / H
            lines.append(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
        if not lines:
            no_boxes += 1
            continue
        shutil.copy(src, OUT / "images" / split / src.name)
        (OUT / "labels" / split / (src.stem + ".txt")).write_text("\n".join(lines))
        kept += 1
    print(f"  kept={kept}  missing_image={missing_img}  no_relevant_boxes={no_boxes}")

for s in ("train", "val"):
    convert(s)