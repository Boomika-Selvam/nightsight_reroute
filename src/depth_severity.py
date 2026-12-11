import numpy as np, cv2
from PIL import Image
from transformers import pipeline

_depth_pipe = None

def get_depth_pipe():
    global _depth_pipe
    if _depth_pipe is None:
        _depth_pipe = pipeline(
            "depth-estimation",
            model="depth-anything/Depth-Anything-V2-Small-hf",
            device=-1,  # CPU
        )
    return _depth_pipe

def depth_map(frame_bgr):
    """Normalised relative depth map (0..1), same size as the frame."""
    h, w = frame_bgr.shape[:2]
    rgb = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    d = np.array(get_depth_pipe()(rgb)["depth"], dtype=np.float32)
    d = cv2.resize(d, (w, h))
    return (d - d.min()) / (d.max() - d.min() + 1e-6)

def severity(dmap, box, frame_shape, resid=None, w_depth=0.7, w_area=0.3,
             min_area_frac=0.002, max_area_frac=0.25, depth_scale=0.20, debug=False):
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)

    area_frac = ((x2 - x1) * (y2 - y1)) / (w * h)
    if area_frac < min_area_frac:
        return 0.0, 0.0, area_frac

    if resid is None:
        resid = depth_residual(dmap)
    inner = resid[y1:y2, x1:x2]
    dip = -float(np.percentile(inner, 20))          # how far the deepest part sits below the road
    depth_score = float(np.clip(dip / depth_scale, 0.0, 1.0))
    area_score = min(1.0, area_frac / max_area_frac)

    if debug:
        print(f"  p20 residual={-dip:.3f}  dip={dip:.3f}  depth_score={depth_score:.2f}")
    return w_depth * depth_score + w_area * area_score, depth_score, area_frac
def depth_residual(dmap, horizon_frac=0.30, step=4):
    """Relative depth minus the fitted road plane. Negative = dip below the road."""
    h, w = dmap.shape
    y0 = int(h * horizon_frac)
    ys, xs = np.mgrid[y0:h:step, 0:w:step]
    Y = (ys.ravel() / h).astype(np.float32)
    X = (xs.ravel() / w).astype(np.float32)
    D = dmap[y0:h:step, 0:w:step].ravel()
    A = np.stack([Y, X, np.ones_like(Y)], axis=1)

    keep = np.ones(len(D), bool)
    for _ in range(4):                       # robust fit: drop outliers each round
        coef, *_ = np.linalg.lstsq(A[keep], D[keep], rcond=None)
        res = D - A @ coef
        sd = res[keep].std() + 1e-6
        keep = np.abs(res) < 1.5 * sd

    Yf, Xf = np.mgrid[0:h, 0:w]
    plane = coef[0] * (Yf / h) + coef[1] * (Xf / w) + coef[2]
    return (dmap - plane) / (np.abs(plane) + 1e-6)
def analyse_potholes(frame_bgr, boxes_xyxy, confs, dip_threshold_pct=5.0):
    """
    Returns a list of dicts, one per pothole:
    {box, conf, dip_pct, severity, flagged}
    """
    if len(boxes_xyxy) == 0:
        return []

    dmap = depth_map(frame_bgr)
    resid = depth_residual(dmap)
    h, w = frame_bgr.shape[:2]

    results = []
    for b, c in zip(boxes_xyxy, confs):
        x1, y1, x2, y2 = [int(v) for v in b]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        inner = resid[y1:y2, x1:x2]
        dip_pct = max(0.0, -float(np.percentile(inner, 20))) * 100.0

        sev, _, _ = severity(dmap, b, frame_bgr.shape, resid=resid)
        results.append({
            "box": (x1, y1, x2, y2),
            "conf": float(c),
            "dip_pct": dip_pct,
            "severity": sev,
            "flagged": dip_pct >= dip_threshold_pct,
        })
    return results


def draw_potholes(frame_bgr, results):
    """Red box + % for flagged potholes, green box + % for minor ones."""
    out = frame_bgr.copy()
    for r in results:
        x1, y1, x2, y2 = r["box"]
        color = (0, 0, 255) if r["flagged"] else (0, 200, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f'{r["dip_pct"]:.1f}% down'
        cv2.putText(out, label, (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return out