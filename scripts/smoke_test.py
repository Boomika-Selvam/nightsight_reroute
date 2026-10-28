import sys; sys.path.insert(0, ".")
from collections import defaultdict, Counter
from src.common.events import EventBus
from src.common import config as C
from src.sim.road_graph import build_grid
from src.sim.traffic_sim import TrafficSim

bus = EventBus()
G = build_grid()
sim = TrafficSim(G, bus)

speeds = defaultdict(list)
bus.subscribe(C.GPS, lambda ev: speeds[ev.payload["edge"]].append(
    (ev.payload["t"], ev.payload["speed"])))

usage = Counter(e for v in sim.vehicles for e in zip(v.route, v.route[1:]))
hazard_edge = usage.most_common(1)[0][0]
print("Hazard edge:", hazard_edge)

for t in range(300):
    if t == 120:
        sim.inject_hazard(hazard_edge, 0.1)
    sim.step()
    bus.drain()

before = [s for t, s in speeds[hazard_edge] if t <= 120]
after = [s for t, s in speeds[hazard_edge] if t > 120]
print(f"Mean speed before: {sum(before)/max(len(before),1):.1f} m/s")
print(f"Mean speed after : {sum(after)/max(len(after),1):.1f} m/s")
