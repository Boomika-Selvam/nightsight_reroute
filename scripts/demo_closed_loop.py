r"""Closed-loop demo: traffic slows -> congestion detected -> vision check -> consensus ->
reroute -> hazard disappears -> clearing check -> cleared -> routes restored.

Run from the project root (python -m, no .py):
    python -m scripts.demo_closed_loop                       # one scenario, 5 seeds
    python -m scripts.demo_closed_loop --ablate --seeds 30   # compare K-of-N consensus settings
    python -m scripts.demo_closed_loop --type animal --severity 0.8 --recall 0.7

Vision is SIMULATED here (src/sim/sim_vision.py): detections are drawn from the ground truth with
the --recall and --fp-rate you give. Use the recall / false-alarm rates you measured on real video.
"""
import argparse
import statistics
from collections import Counter

from src.common import config as C
from src.common.events import EventBus
from src.congestion.monitor import CongestionMonitor
from src.consensus.consensus import HazardConsensus
from src.routing.router import HazardRouter
from src.sim.road_graph import build_grid
from src.sim.sim_vision import SimVision
from src.sim.traffic_sim import TrafficSim
from src.vision.hazards import HAZARD_TYPES, Hazard

def _noise(seed, vid, t):
    """Deterministic 0.9-1.0 speed noise that depends only on (seed, vehicle, second)."""
    x = ((seed + 1) * 73856093) ^ (vid * 19349663) ^ (t * 83492791)
    x = ((x ^ (x >> 13)) * 1274126177) & 0xFFFFFFFF
    return 0.9 + 0.1 * ((x ^ (x >> 16)) & 0xFFFF) / 65535.0


class PairedSim(TrafficSim):
    """TrafficSim whose random speed noise is fixed per (seed, vehicle, second), so a run with the
    system and a run without it differ only because of what the system did, not because of luck."""

    def __init__(self, *args, noise_seed=0, **kw):
        super().__init__(*args, **kw)
        self.noise_seed = noise_seed

    def step(self, dt=1.0):
        self.t += dt
        for v in self.vehicles:
            if v.done:
                continue
            e = v.edge
            speed = (self.G.edges[e]["free_flow"] * self.hazards.get(e, 1.0)
                     * _noise(self.noise_seed, v.id, int(self.t)))
            v.pos += speed * dt
            if v.pos >= self.G.edges[e]["length"]:
                v.pos, v.i = 0.0, v.i + 1
                if v.i + 1 >= len(v.route):
                    v.done = True
            self.bus.publish(C.GPS, vehicle=v.id, edge=e, speed=speed, t=self.t)


ap = argparse.ArgumentParser()
ap.add_argument("--type", default="stopped_vehicle", choices=HAZARD_TYPES)
ap.add_argument("--severity", type=float, default=0.9)
ap.add_argument("--inject-at", type=float, default=30)
ap.add_argument("--clear-at", type=float, default=300)
ap.add_argument("--max-t", type=float, default=700)
ap.add_argument("--vehicles", type=int, default=40)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--recall", type=float, default=0.85, help="chance the detector sees a real hazard in one frame")
ap.add_argument("--fp-rate", type=float, default=None, help="chance of a false alarm per frame")
ap.add_argument("--k", type=int, default=C.CONSENSUS_K)
ap.add_argument("--n", type=int, default=C.CONSENSUS_N)
ap.add_argument("--recheck", type=float, default=15, help="seconds between vision rechecks of an active hazard")
ap.add_argument("--hold", type=float, default=60, help="vision-only clearance hold when no speed data")
ap.add_argument("--ablate", action="store_true")
a = ap.parse_args()
FP = a.fp_rate if a.fp_rate is not None else (0.15 if a.ablate else 0.05)
FACTOR = Hazard(a.type, (0, 0, 1, 1), 0.9, a.severity).speed_factor


def run(seed, system, scenario, k, n):
    """scenario 'hazard': a real hazard slows traffic.  'jam': traffic slows, nothing visible."""
    G, bus = build_grid(), EventBus()
    sim = PairedSim(G, bus, n_vehicles=a.vehicles, seed=seed, noise_seed=seed)
    usage = Counter(e for v in sim.vehicles for e in zip(v.route, v.route[1:]))
    edge = usage.most_common(1)[0][0]
    planned = {v.id for v in sim.vehicles if edge in zip(v.route, v.route[1:])}
    truth, first, timeline, confirms = {}, {}, [], []
    for ty in (C.CONGESTION_DETECTED, C.HAZARD_CONFIRMED, C.HAZARD_CLEARING, C.HAZARD_CLEARED):
        def note(ev, ty=ty):
            t = ev.payload.get("t", sim.t)
            first.setdefault(ty, t)
            timeline.append((round(t, 1), ty, ev.payload.get("type", "")))
            if ty == C.HAZARD_CONFIRMED:
                confirms.append(t)
        bus.subscribe(ty, note)
    router = None
    if system:
        monitor = CongestionMonitor(bus, G)
        consensus = HazardConsensus(bus, k, n, speed_status=monitor.speed_status, hold_s=a.hold)
        SimVision(bus, consensus, truth, recall=a.recall, fp_rate=FP, seed=seed + 100)
        router = HazardRouter(sim, bus)
    last_check = {}
    bus.subscribe(C.VISION_CHECK_REQUESTED, lambda ev: last_check.__setitem__(ev.payload["edge"], ev.payload["t"]))
    finish, injected, cleared = {}, False, False
    while sim.t < a.max_t:
        if not injected and sim.t >= a.inject_at:
            sim.inject_hazard(edge, FACTOR); injected = True
            if scenario == "hazard":
                truth[edge] = (a.type, a.severity)
        if injected and not cleared and sim.t >= a.clear_at:
            sim.clear_hazard(edge); truth.pop(edge, None); cleared = True
        if router:
            for s in router.store.active():           # keep re-checking segments with an active hazard
                if sim.t - last_check.get(s.edge, -1e9) >= a.recheck:
                    bus.publish(C.VISION_CHECK_REQUESTED, edge=s.edge, reason="recheck", t=sim.t)
        sim.step(1.0)
        bus.drain()
        for v in sim.vehicles:
            if v.done and v.id not in finish:
                finish[v.id] = sim.t
    trip = statistics.mean(finish.get(i, a.max_t) for i in planned)
    return dict(edge=edge, planned=len(planned), finish=finish, planned_ids=planned, trip=trip, first=first, timeline=timeline,
                confirms=confirms, rerouted=sum(r["vehicles_rerouted"] for r in router.log) if router else 0)


if a.ablate:
    print(f"Consensus ablation: recall {a.recall}, false-alarm rate {FP} per frame, {a.seeds} seeds\n")
    print(f"{'K-of-N':8s} {'real hazard confirmed':>22s} {'mean confirm delay':>19s} {'false confirmations in a plain jam':>36s}")
    for k, n in [(1, 1), (2, 3), (3, 5)]:
        real = [run(s, True, "hazard", k, n) for s in range(a.seeds)]
        jam = [run(s, True, "jam", k, n) for s in range(a.seeds)]
        ok = [r for r in real if C.HAZARD_CONFIRMED in r["first"]]
        delay = statistics.mean(r["first"][C.HAZARD_CONFIRMED] - a.inject_at for r in ok) if ok else float("nan")
        fp = sum(1 for r in jam if r["confirms"])
        print(f"{k}-of-{n:<4d} {100 * len(ok) / a.seeds:21.0f}% {delay:17.1f} s {100 * fp / a.seeds:33.0f}% of runs")
    print("\n(False alarms here are independent per frame; real ones can persist, so test on real clips too.)")
    raise SystemExit

print(f"Hazard {a.type} severity {a.severity} (speed factor {FACTOR:.2f}), recall {a.recall}, false alarms {FP}/frame, "
      f"consensus {a.k}-of-{a.n}\n")
rows = []
for seed in range(a.seeds):
    base = run(seed, False, "hazard", a.k, a.n)
    sysm = run(seed, True, "hazard", a.k, a.n)
    f = sysm["first"]
    rel = lambda ty: f"{f[ty] - a.inject_at:5.0f}s" if ty in f else "  never"
    clr = f"{f[C.HAZARD_CLEARED] - a.clear_at:4.0f}s" if C.HAZARD_CLEARED in f else "never"
    gain = 100 * (base["trip"] - sysm["trip"]) / base["trip"]
    rows.append((base["trip"], sysm["trip"]))
    print(f"seed {seed}: congestion after {rel(C.CONGESTION_DETECTED)}, confirmed after {rel(C.HAZARD_CONFIRMED)}, "
          f"cleared {clr} after it disappeared | rerouted {sysm['rerouted']} | "
          f"trip {base['trip']:.0f}s -> {sysm['trip']:.0f}s ({abs(gain):.1f}% {'faster' if gain >= 0 else 'slower'})")
    if seed == 0:
        timeline = sysm["timeline"]
print("\nEvent timeline, seed 0 (sim seconds):")
for t, ty, hz in timeline:
    print(f"   t={t:6.1f}  {ty:22s} {hz}")
off, on = statistics.mean(r[0] for r in rows), statistics.mean(r[1] for r in rows)
print(f"\nAverage trip time of affected vehicles: {off:.0f}s without the system, {on:.0f}s with it ({abs(100 * (off - on) / off):.1f}% {'faster' if on <= off else 'slower'})")
