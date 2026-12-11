r"""Rerouting demo on the simulated city grid: with the router vs. without it.

Run from the project root (python -m, no .py):
    python -m scripts.demo_reroute
    python -m scripts.demo_reroute --type animal --severity 0.8 --seeds 10

What happens in each run:
  1. 40 simulated vehicles drive routes across a 6x6 grid.
  2. A hazard appears on the busiest road segment (the real world slows traffic there at once).
  3. After --detect-delay seconds the "vision system" confirms it: HAZARD_CONFIRMED is published.
     Only the run WITH the router reacts to it. The run without it keeps its old routes.
  4. After --clear-at the hazard disappears and HAZARD_CLEARED is published.
Reported: average trip time for the vehicles that were planning to use that segment.
"""
import argparse
import statistics
from collections import Counter

from src.common import config as C
from src.common.events import EventBus
from src.routing.router import HazardRouter, confirm_payload
from src.sim.road_graph import build_grid
from src.sim.traffic_sim import TrafficSim
from src.vision.hazards import HAZARD_TYPES, Hazard

ap = argparse.ArgumentParser()
ap.add_argument("--type", default="stopped_vehicle", choices=HAZARD_TYPES)
ap.add_argument("--severity", type=float, default=0.9)
ap.add_argument("--inject-at", type=float, default=30)
ap.add_argument("--detect-delay", type=float, default=5, help="seconds from hazard appearing to confirmation")
ap.add_argument("--clear-at", type=float, default=150)
ap.add_argument("--clear-delay", type=float, default=10)
ap.add_argument("--vehicles", type=int, default=40)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--max-t", type=float, default=1500)
a = ap.parse_args()

hazard = Hazard(a.type, (0, 0, 1, 1), 0.9, a.severity)
print(f"Hazard: {a.type}, severity {a.severity} -> traffic speed factor {hazard.speed_factor:.2f}\n")


def run(seed, use_router):
    G, bus = build_grid(), EventBus()
    sim = TrafficSim(G, bus, n_vehicles=a.vehicles, seed=seed)
    usage = Counter(e for v in sim.vehicles for e in zip(v.route, v.route[1:]))
    edge, n_use = usage.most_common(1)[0]
    planned = {v.id for v in sim.vehicles if edge in zip(v.route, v.route[1:])}
    router = HazardRouter(sim, bus) if use_router else None
    finish, injected, confirmed, cleared, announced = {}, False, False, False, False
    while sim.t < a.max_t and len(finish) < len(sim.vehicles):
        if not injected and sim.t >= a.inject_at:
            sim.inject_hazard(edge, hazard.speed_factor); injected = True
        if injected and not confirmed and sim.t >= a.inject_at + a.detect_delay:
            bus.publish(C.HAZARD_CONFIRMED, **confirm_payload(edge, hazard, 0.9)); confirmed = True
        if not cleared and sim.t >= a.clear_at:
            sim.clear_hazard(edge); cleared = True
        if cleared and not announced and sim.t >= a.clear_at + a.clear_delay:
            bus.publish(C.HAZARD_CLEARED, edge=edge); announced = True
        sim.step(1.0)
        bus.drain()
        for v in sim.vehicles:
            if v.done and v.id not in finish:
                finish[v.id] = sim.t
    times = [finish.get(i, a.max_t) for i in planned]
    return edge, len(planned), statistics.mean(times), router


rows = []
for seed in range(a.seeds):
    edge, n, t_off, _ = run(seed, False)
    _, _, t_on, router = run(seed, True)
    moved = sum(r["vehicles_rerouted"] for r in router.log)
    ms = max(r["compute_ms"] for r in router.log)
    rows.append((t_off, t_on))
    print(f"seed {seed}: hazard on {edge}, {n} vehicles planned to use it | "
          f"mean trip {t_off:6.1f}s without router, {t_on:6.1f}s with router "
          f"({100 * (t_off - t_on) / t_off:.1f}% faster) | rerouted {moved}, slowest handler {ms:.1f} ms")
    if seed == 0:
        first_log = router.log

print("\nRouter log for seed 0:")
for r in first_log:
    print("  ", r)
off, on = statistics.mean(r[0] for r in rows), statistics.mean(r[1] for r in rows)
print(f"\nAverage over {a.seeds} seeds: {off:.1f}s without router, {on:.1f}s with router "
      f"({100 * (off - on) / off:.1f}% faster)")
