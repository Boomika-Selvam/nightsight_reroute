"""NightSight-Reroute showcase  ->  streamlit run app.py   (run from D:\\nightsight-reroute)
Tab 1: upload a dashcam video -> pothole, speed bump, animal and stopped vehicle detected in ONE pass
Tab 2: rerouting graph driven by the confirmed hazard
"""
import csv, io, json, tempfile, zipfile
from collections import deque
from pathlib import Path

import cv2
import streamlit as st

from src.vision.hazards import HAZARD_PROFILE
from src.vision.pipeline import VisionPipeline, draw_hazards, make_bgr_enhancer

ROOT = Path(__file__).resolve().parent
POTHOLE_W = ROOT / "models/pothole_best.pt"
BUMP_W = ROOT / "models/speedbump_best.pt"

NAME = {"pothole": "Pothole", "speed_bump": "Speed bump", "animal": "Animal", "stopped_vehicle": "Stopped vehicle"}
ICON = {"pothole": "🕳️", "speed_bump": "〰️", "animal": "🐄", "stopped_vehicle": "🚧"}

st.set_page_config(page_title="NightSight-Reroute", page_icon="🌙", layout="wide")
st.markdown("""<style>
.hero h1{margin:0;font-size:1.9rem}.hero h1 span{color:#ffb020}
.hero p{color:#8b97b8;margin:.1rem 0 1rem}
.chip{display:inline-block;padding:3px 12px;border-radius:99px;border:1px solid #24304f;font-weight:600;font-size:.85rem;margin:0 6px 6px 0}
.chip.bad{color:#ff5d6c;border-color:#ff5d6c}.chip.ok{color:#3ddc97;border-color:#3ddc97}
[data-testid=stMetric]{background:#121a30;border:1px solid #24304f;border-radius:12px;padding:10px 14px}
</style>
<div class="hero"><h1>🌙 NightSight<span>-Reroute</span></h1>
<p>Hazard-aware rerouting via night-robust vision detection</p></div>""", unsafe_allow_html=True)


@st.cache_resource
def get_enhancer():
    return make_bgr_enhancer()


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def probe(pipe, img, tag, best):
    """Debug: ask the COCO model for ANY animal-like class at a very low confidence."""
    r = pipe.animals.model.predict(img, imgsz=pipe.imgsz, conf=0.05, device=pipe.device, verbose=False)[0]
    for c, k in zip(r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
        if 14 <= int(k) <= 23:                      # bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe
            key = (tag, r.names[int(k)])
            n, top = best.get(key, (0, 0.0))
            best[key] = (n + 1, max(top, float(c)))


def run_video(path, pipe, sample_fps, debug=False, enhancer=None):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    step = max(1, round(fps / sample_fps))
    win, active = deque(maxlen=5), set()
    res = {"sampled": 0, "shots": [], "events": [], "counts": {k: 0 for k in HAZARD_PROFILE}, "probe": {}}
    bar, i = st.progress(0.0, text="Analysing video..."), 0
    while True:                                   # frames must stay in time order (vehicle tracker)
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            t = i / fps
            hz = pipe.process(frame, t, ego_speed=st.session_state.get("ego") or None)
            # animals: always also look at the RAW frame (the COCO model does worse on Zero-DCE output)
            seen = [h.box for h in hz if h.type == "animal"]
            for a in pipe.animals.detect(frame):
                if all(iou(a.box, b) < 0.5 for b in seen):
                    a.extra["t"] = round(t, 2)
                    hz.append(a)
            if debug:
                probe(pipe, frame, "raw frame", res["probe"])
                if enhancer is not None:
                    probe(pipe, enhancer(frame), "Zero-DCE frame", res["probe"])
            res["sampled"] += 1
            win.append(hz)
            for ty in HAZARD_PROFILE:             # 3-of-5 consensus, per hazard type
                votes = sum(any(h.type == ty for h in w) for w in win)
                if votes >= 3 and ty not in active:
                    active.add(ty)
                    sev = max(h.severity for w in win for h in w if h.type == ty)
                    res["events"].append({"t": t, "type": ty, "votes": votes, "severity": sev})
                elif votes == 0:
                    active.discard(ty)
            if hz:
                img = draw_hazards(frame, hz)
                h_, w_ = img.shape[:2]
                img = cv2.resize(img, (960, int(960 * h_ / w_)))
                res["shots"].append({"t": t, "jpg": cv2.imencode(".jpg", img)[1].tobytes(),
                                     "hz": [(h.type, h.conf, h.severity, h.extra) for h in hz]})
                for ty in {h.type for h in hz}:
                    res["counts"][ty] += 1
            bar.progress(min(i / total, 1.0))
        i += 1
    cap.release()
    bar.empty()
    return res


def make_zip(res):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        rows = [["time_s", "type", "conf", "severity", "extra"]]
        for s in res["shots"]:
            z.writestr(f"frames/t{s['t']:07.2f}s.jpg", s["jpg"])
            rows += [[f"{s['t']:.2f}", ty, f"{c:.2f}", f"{sv:.2f}", json.dumps(ex, default=str)]
                     for ty, c, sv, ex in s["hz"]]
        out = io.StringIO()
        csv.writer(out).writerows(rows)
        z.writestr("hazards.csv", out.getvalue())
    return buf.getvalue()


# ---------------- rerouting graph helpers ----------------
NODES = {"S": (60, 190), "A": (210, 70), "B": (210, 310), "C": (420, 70),
         "D": (420, 310), "M": (420, 190), "T": (660, 190)}
EDGES = [("S", "A", 4), ("S", "B", 5), ("A", "C", 4), ("B", "D", 4), ("A", "M", 3),
         ("B", "M", 3), ("C", "T", 5), ("D", "T", 5), ("M", "T", 4)]


def dijkstra(w):
    d, prev, todo = {k: 1e9 for k in NODES}, {}, set(NODES)
    d["S"] = 0
    while todo:
        u = min(todo, key=d.get)
        todo.discard(u)
        for a, b, _ in EDGES:
            v = b if a == u else a if b == u else None
            if v in todo and d[u] + w[(a, b)] < d[v]:
                d[v], prev[v] = d[u] + w[(a, b)], u
    p = ["T"]
    while p[0] != "S":
        p.insert(0, prev[p[0]])
    return p, d["T"]


def graph_svg(route, ghost, hazard, icon):
    on = lambda p: {frozenset(x) for x in zip(p, p[1:])}
    r, g, s = on(route), on(ghost) if ghost else set(), []
    for a, b, _ in EDGES:
        (x1, y1), (x2, y2), k = NODES[a], NODES[b], frozenset((a, b))
        col = "#ff5d6c" if (a, b) == hazard else "#24304f"
        s.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="10" stroke-linecap="round"/>')
        if k in g and k not in r:
            s.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#8b97b8" stroke-width="3" stroke-dasharray="4 8"/>')
        if k in r:
            s.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#5ab0ff" stroke-width="4" stroke-dasharray="10 8"/>')
        if (a, b) == hazard:
            s.append(f'<text x="{(x1+x2)/2-11}" y="{(y1+y2)/2+8}" font-size="26">{icon}</text>')
    for k, (x, y) in NODES.items():
        lab = {"S": "Origin", "T": "Destination"}.get(k, k)
        s.append(f'<circle cx="{x}" cy="{y}" r="10" fill="#121a30" stroke="#8b97b8" stroke-width="2"/>'
                 f'<text x="{x}" y="{y-18}" text-anchor="middle" fill="#8b97b8" font-size="12">{lab}</text>')
    return ('<svg viewBox="0 0 720 380" style="width:100%;background:#0b1020;border:1px solid #24304f;border-radius:12px">'
            + "".join(s) + "</svg>")


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Detector settings")
    c_pot = st.slider("Pothole confidence", 0.1, 0.9, 0.35, 0.05)
    c_bump = st.slider("Speed bump confidence", 0.1, 0.9, 0.25, 0.05)
    c_ani = st.slider("Animal confidence", 0.1, 0.9, 0.30, 0.05)
    fps = st.slider("Frames analysed per second", 1, 5, 2)
    dip = st.slider("Ignore potholes shallower than (% below road)", 0.0, 30.0, 5.0, 0.5)
    night = st.checkbox("Apply Zero-DCE low-light enhancement", True)
    debug = st.checkbox("Debug animal detection (slower)", False)
    st.number_input("Ego speed in m/s (0 = unknown / fixed camera)", 0.0, 40.0, 0.0, 1.0, key="ego")

tab1, tab2 = st.tabs(["🎥 Hazard detection", "🗺️ Rerouting graph"])

# ---------------- tab 1 ----------------
with tab1:
    video = st.file_uploader("Upload a dashcam video", type=["mp4", "avi", "mov", "mkv"])
    if video and st.button("Detect hazards", type="primary"):
        tmp = Path(tempfile.mkdtemp())
        vpath = tmp / video.name
        vpath.write_bytes(video.getbuffer())
        with st.spinner("Loading models..."):      # fresh pipeline per video so the vehicle tracker starts clean
            pipe = VisionPipeline(pothole_weights=str(POTHOLE_W), bump_weights=str(BUMP_W),
                                  enhance=get_enhancer() if night else None,
                                  pothole_conf=c_pot, bump_conf=c_bump, min_dip_pct=dip)
            pipe.animals.conf = c_ani
        res = run_video(vpath, pipe, fps, debug, get_enhancer())
        res["zip"] = make_zip(res)
        st.session_state["res"] = res

    res = st.session_state.get("res")
    if res:
        done = {e["type"] for e in res["events"]}
        cols = st.columns(4)
        for col, ty in zip(cols, HAZARD_PROFILE):
            col.metric(f"{ICON[ty]} {NAME[ty]}", f"{res['counts'][ty]} frames",
                       "confirmed" if ty in done else "not confirmed", delta_color="off")
        st.caption(f"{res['sampled']} frames analysed · a hazard is confirmed when it appears in 3 of the last 5 sampled frames")
        if res["events"]:
            for e in res["events"]:
                st.markdown(f'<span class="chip bad">⚠ {ICON[e["type"]]} {NAME[e["type"]]} · {e["t"]:.1f}s · '
                            f'severity {e["severity"]:.2f}</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="chip ok">● No confirmed hazard</span>', unsafe_allow_html=True)

        shown = st.multiselect("Show frames with", list(HAZARD_PROFILE), [t for t in HAZARD_PROFILE if res["counts"][t]],
                               format_func=lambda t: f"{ICON[t]} {NAME[t]}")
        grid = st.columns(3)
        n = 0
        for s in res["shots"]:
            if not any(h[0] in shown for h in s["hz"]):
                continue
            with grid[n % 3]:
                st.image(s["jpg"], caption=f'{s["t"]:.1f}s')
                for ty, c, sv, ex in s["hz"]:
                    detail = (f", {ex['dip_pct']:.1f}% below road" if "dip_pct" in ex else
                              f", {ex['rise_pct']:.1f}% above road" if "rise_pct" in ex else
                              f", {ex['label']}" if "label" in ex else "")
                    st.caption(f"{ICON[ty]} {NAME[ty]}: conf {c:.2f}, severity {sv:.2f}{detail}")
            n += 1
            if n >= 120:
                break
        if res.get("probe"):
            with st.expander("Animal debug: best score the COCO model gave at confidence 0.05+", expanded=True):
                rows = sorted(res["probe"].items(), key=lambda kv: -kv[1][1])
                st.table([{"input": k[0], "class": k[1], "frames seen": v[0], "best score": round(v[1], 2)} for k, v in rows]
                         or [{"input": "-", "class": "no animal-like class at all", "frames seen": 0, "best score": 0}])
                st.caption(f"Your animal slider is {c_ani:.2f} and only dog, horse, sheep and cow are kept. "
                           "A class missing from that list, or a best score under the slider, explains a miss.")
        st.download_button("Download frames + CSV", res["zip"], "hazard_frames.zip")
    else:
        st.info("Upload a dashcam video and click **Detect hazards**.")

# ---------------- tab 2 ----------------
with tab2:
    res = st.session_state.get("res")
    events = res["events"] if res else []
    if events:
        pick = st.selectbox("Confirmed hazard", range(len(events)),
                            format_func=lambda i: f'{ICON[events[i]["type"]]} {NAME[events[i]["type"]]} @ {events[i]["t"]:.1f}s '
                                                  f'(severity {events[i]["severity"]:.2f})')
        ty, sev = events[pick]["type"], events[pick]["severity"]
    else:
        st.caption("No confirmed hazard yet. Run detection first, or preview a reroute manually.")
        ty = st.selectbox("Hazard type", list(HAZARD_PROFILE), format_func=lambda t: f"{ICON[t]} {NAME[t]}")
        sev = st.slider("Severity", 0.1, 1.0, 0.6, 0.05)
    prof = HAZARD_PROFILE[ty]
    factor = max(0.05, 1.0 - prof["max_slowdown"] * sev)           # same rule as Hazard.speed_factor
    labels = [f"{a}–{b}" for a, b, _ in EDGES]
    c1, c2 = st.columns(2)
    seg = EDGES[labels.index(c1.selectbox("Road segment with the hazard", labels, labels.index("A–M")))]
    state = c2.radio("Hazard state", ["Confirmed", "Cleared"], horizontal=True)
    base = {(a, b): w for a, b, w in EDGES}
    cur = dict(base)
    if state == "Confirmed":
        cur[(seg[0], seg[1])] = base[(seg[0], seg[1])] / factor    # travel time = length / speed
    old, oc = dijkstra(base)
    new, nc = dijkstra(cur)
    m = st.columns(4)
    m[0].metric("Hazard", f"{ICON[ty]} {NAME[ty]}")
    m[1].metric("Speed on segment", f"{factor * 100:.0f}% of free-flow" if state == "Confirmed" else "100%")
    m[2].metric("Route cost", f"{nc:.1f}", f"{nc - oc:+.1f}" if abs(nc - oc) > 1e-9 else None, delta_color="inverse")
    m[3].metric("Route", " → ".join(new))
    st.markdown(graph_svg(new, old if new != old else None, (seg[0], seg[1]) if state == "Confirmed" else None, ICON[ty]),
                unsafe_allow_html=True)
    st.caption(("Persistent hazard: stays until a fresh vision check clears it." if prof["persistent"]
                else "Transient hazard: expected to move on by itself.") +
               " Blue = active route · dotted grey = route before · red = hazard segment")
