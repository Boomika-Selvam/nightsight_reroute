import shutil, yaml
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MW   = ROOT / "data" / "MWPD"
OUT  = ROOT / "data" / "hazard"

names = yaml.safe_load(open(MW / "data.yaml"))["names"]
names = list(names.values()) if isinstance(names, dict) else list(names)
print("MWPD classes:", names)

cmap = {0: 0} if len(names) == 1 else {i: 0 for i, n in enumerate(names) if "pothole" in n.lower()}
print("class map:", cmap)

def to_box(parts):
    if len(parts) == 5:                              # already a box
        return parts[1:]
    xs = [float(v) for v in parts[1::2]]             # polygon -> bounding box
    ys = [float(v) for v in parts[2::2]]
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    return [f"{(x1+x2)/2:.6f}", f"{(y1+y2)/2:.6f}", f"{x2-x1:.6f}", f"{y2-y1:.6f}"]

for src, dst in (("train", "train"), ("valid", "val")):
    (OUT / "images" / dst).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / dst).mkdir(parents=True, exist_ok=True)
    n = 0
    for img in (MW / src / "images").iterdir():
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        lbl = MW / src / "labels" / (img.stem + ".txt")
        lines = []
        if lbl.exists():
            for ln in lbl.read_text().splitlines():
                p = ln.split()
                if p and int(p[0]) in cmap:
                    lines.append(" ".join([str(cmap[int(p[0])])] + to_box(p)))
        if not lines:
            continue
        shutil.copy(img, OUT / "images" / dst / f"mwpd_{img.name}")
        (OUT / "labels" / dst / f"mwpd_{img.stem}.txt").write_text("\n".join(lines))
        n += 1
    print(f"{src} -> {dst}: {n} images")
    