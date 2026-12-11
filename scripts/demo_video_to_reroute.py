r"""Real video in, rerouting out: a clip acts as the camera on the hazard segment of the simulator.

Run from the project root (python -m, no .py):
    python -m scripts.demo_video_to_reroute test_clips\night_bump_01.mp4 --type pothole --severity 0.8 --dce
Options:
    --type / --severity   what the clip REALLY shows; this is what slows simulated traffic.
                          The vision pipeline then has to find it on its own.
    --ego 6               ego speed in m/s of the camera vehicle (used by the stopped-vehicle rule)
    --dce                 Zero-DCE enhancement      --no-depth   faster, flat severity 0.5
    --force-check-at 40   ask for a vision check of the hazard segment at this sim second even if
                          traffic is not slow enough to raise a congestion alert (for mild hazards
                          such as speed bumps; think of it as a patrol or crowd-report check)
    --clear-at 300        sim second when the hazard disappears; after that the camera shows an
                          empty road (a single clip cannot show its own disappearance)
Flow: traffic slows -> congestion detected -> the next frames of the clip go through the REAL
VisionPipeline -> consensus -> HAZARD_CONFIRMED -> router -> vehicles re-planned.
"""
import argparse
import statistics
from collections import Counter

from src.common import config as C
from src.common.events import EventBus
from src.congestion.monitor import CongestionMonitor
from src.consensus.consensus import HazardConsensus
from src.routing.router import HazardRouter
from src.sim.clip_vision import ClipFeed, ClipVision
from src.sim.paired_sim import PairedSim
from src.sim.road_graph import build_grid
from src.vision.hazards import HAZARD_TYPES, Hazard
from src.vision.pipeline import VisionPipeline, make_bgr_enhancer

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--type", default="pothole", choices=HAZARD_TYPES)
ap.add_argument("--severity", type=float, default=0.8)
ap.add_argument("--ego", type=float, default=None)
ap.add_argument("--fps", type=float, default=5.0)
ap.add_argument("--dce", action="store_true")
ap.add_argument("--no-depth", action="store_true")
ap.add_argument("--inject-at", type=float, default=30)
ap.add_argument("--clear-at", type=float, default=300)
ap.add_argument("--force-check-at", type=float, default=None)
ap.add_argument("--max-t", type=float, default=700)
ap.add_argument("--vehicles", type=int, default=40)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--recheck", type=float, default=15)
ap.add_argument("--hold", type=float, default=60)
a = ap.parse_args()
FACTOR = Hazard(a.type, (0, 0, 1, 1), 0.9, a.severity).speed_factor


def build(seed):
    G, bus = build_grid(), EventBus()
    sim = PairedSim(G, bus, n_vehicles=a.vehicles, seed=seed, noise_seed=seed)
    usage = Counter(e for v in sim.vehicles for e in zip(v.route, v.route[1:]))
    edge = usage.most_common(1)[0][0]
    planned = {v.id for v in sim.vehicles if edge in zip(v.route, v.route[1:])}
    return G, bus, sim, edge, planned


def simulate(system):
    G, bus, sim, edge, planned = build(a.seed)
    state, timeline, last_check, finish = {"cleared": False}, [], {}, {}
    clipvision = router = None
    if system:
        for ty in (C.CONGESTION_DETECTED, C.HAZARD_CONFIRMED, C.HAZARD_CLEARING, C.HAZARD_CLEARED):
            bus.subscribe(ty, lambda ev, ty=ty: timeline.append(
                (round(ev.payload.get("t", sim.t), 1), ty, ev.payload.get("type", ""),
                 round(ev.payload.get("speed_factor", 1.0), 2) if ty == C.HAZARD_CONFIRMED else "")))
        bus.subscribe(C.VISION_CHECK_REQUESTED, lambda ev: last_check.__setitem__(ev.payload["edge"], ev.payload["t"]))
        monitor = CongestionMonitor(bus, G)
        consensus = HazardConsensus(bus, speed_status=monitor.speed_status, hold_s=a.hold)
        pipeline = VisionPipeline(enhance=make_bgr_enhancer() if a.dce else None, use_depth=not a.no_depth)
        clipvision = ClipVision(bus, consensus, pipeline, ClipFeed(a.video, a.fps), edge,
                                active=lambda: not state["cleared"], ego_speed=a.ego)
        router = HazardRouter(sim, bus)
    injected = forced = False
    while sim.t < a.max_t:
        if not injected and sim.t >= a.inject_at:
            sim.inject_hazard(edge, FACTOR); injected = True
        if injected and not state["cleared"] and sim.t >= a.clear_at:
            sim.clear_hazard(edge); state["cleared"] = True
        if router and a.force_check_at is not None and not forced and sim.t >= a.force_check_at:
            bus.publish(C.VISION_CHECK_REQUESTED, edge=edge, reason="forced", t=sim.t)
            forced = True
        if router:
            for s in router.store.active():
                if sim.t - last_check.get(s.edge, -1e9) >= a.recheck:
                    bus.publish(C.VISION_CHECK_REQUESTED, edge=s.edge, reason="recheck", t=sim.t)
        sim.step(1.0)
        bus.drain()
        for v in sim.vehicles:
            if v.done and v.id not in finish:
                finish[v.id] = sim.t
    trip = statistics.mean(finish.get(i, a.max_t) for i in planned)
    return edge, len(planned), trip, timeline, clipvision, router


print(f"Clip: {a.video}\nWhat the clip really shows (slows simulated traffic): {a.type}, severity {a.severity}, "
      f"speed factor {FACTOR:.2f}\n")
edge, n, base, _, _, _ = simulate(False)
_, _, trip, timeline, cv, router = simulate(True)

print(f"Hazard segment {edge}; {n} vehicles planned to use it.\n")
print("Event timeline (sim seconds):")
for t, ty, hz, f in timeline:
    print(f"   t={t:6.1f}  {ty:22s} {hz} {('speed factor ' + str(f)) if f != '' else ''}")
confirmed = {hz for _, ty, hz, _ in timeline if ty == C.HAZARD_CONFIRMED}
print(f"\nVision confirmed: {sorted(confirmed) or 'nothing'}   (clip really shows: {a.type})")
if cv.wall_s:
    per_frame = [w / cv.frames for w in cv.wall_s]
    print(f"Real vision time per check ({cv.frames} frames): mean {statistics.mean(cv.wall_s):.1f}s, "
          f"max {max(cv.wall_s):.1f}s  ({statistics.mean(per_frame) * 1000:.0f} ms per frame)")
moved = sum(r["vehicles_rerouted"] for r in router.log)
gain = 100 * (base - trip) / base
print(f"Vehicles rerouted: {moved}")
print(f"Affected vehicles' mean trip: {base:.0f}s without the system, {trip:.0f}s with it "
      f"({abs(gain):.1f}% {'faster' if gain >= 0 else 'slower'})")
