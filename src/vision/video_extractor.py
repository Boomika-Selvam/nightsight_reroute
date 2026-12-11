import csv
import cv2
from pathlib import Path
from ultralytics import YOLO

_model_cache = {}

def _get_model(weights):
    if weights not in _model_cache:
        _model_cache[weights] = YOLO(weights)
    return _model_cache[weights]


def extract_pothole_frames(video_path, out_dir,
                           weights="models/pothole_best.pt",
                           sample_fps=2, conf=0.35, min_gap_s=1.0,
                           enhance=None, progress_cb=None):
    """Scan a dashcam video and save the frames that contain potholes.

    sample_fps : frames per second to analyse (2 is plenty for a moving car)
    min_gap_s  : minimum seconds between saved frames, to avoid near-duplicates
    enhance    : optional function(frame_bgr) -> frame_bgr, e.g. your Zero-DCE
    """
    out_dir = Path(out_dir)
    (out_dir / "annotated").mkdir(parents=True, exist_ok=True)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)

    model = _get_model(weights)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open video file")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    step = max(1, round(fps / sample_fps))

    hits, last_saved_t, idx = [], -1e9, 0
    while True:
        if idx % step != 0:                      # skip frames cheaply
            if not cap.grab():
                break
            idx += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break

        t = idx / fps
        view = enhance(frame) if enhance else frame
        r = model.predict(view, imgsz=416, conf=conf, device="cpu", verbose=False)[0]

        if len(r.boxes) and (t - last_saved_t) >= min_gap_s:
            name = f"frame_{idx:06d}_t{t:07.2f}s.jpg"
            cv2.imwrite(str(out_dir / "raw" / name), frame)
            cv2.imwrite(str(out_dir / "annotated" / name), r.plot())
            hits.append({
                "file": name, "frame": idx, "time_s": round(t, 2),
                "potholes": len(r.boxes),
                "max_conf": round(float(r.boxes.conf.max()), 3),
            })
            last_saved_t = t

        idx += 1
        if progress_cb:
            progress_cb(min(idx / total, 1.0))
    cap.release()

    with open(out_dir / "detections.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "frame", "time_s", "potholes", "max_conf"])
        w.writeheader()
        w.writerows(hits)
    return hits