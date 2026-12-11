"""Event-driven dynamic rerouting.

Nothing runs on a timer. The router only wakes up on two events:
  HAZARD_CONFIRMED  -> raise the cost of that road segment, re-plan the vehicles that still have
                       it ahead of them, and switch only if the saving is worth it
  HAZARD_CLEARED    -> restore the segment's normal cost and let diverted vehicles switch back

Segment cost model:  weight = base_time / speed_factor
(e.g. speed_factor 0.2 = traffic crawls at 20% of free flow = the segment takes 5x longer).
A vehicle already on the hazardous segment cannot turn around, so only edges AFTER the one it is
currently on count as "ahead".

Payload of HAZARD_CONFIRMED / HAZARD_CLEARED:
    edge=((r1,c1),(r2,c2)), speed_factor=float, type=str, severity=float, confidence=float
Build it from a vision Hazard with confirm_payload(edge, hazard, confidence).
"""
from __future__ import annotations

import time
from collections import defaultdict

import networkx as nx

from src.common import config as C
from src.state.segment_state import SegmentStateStore, as_edge


def confirm_payload(edge, hazard, confidence=1.0) -> dict:
    """Bridge from the vision module's Hazard to the HAZARD_CONFIRMED event payload."""
    return dict(edge=edge, type=hazard.type, severity=hazard.severity,
                speed_factor=hazard.speed_factor, confidence=confidence)


class HazardRouter:
    def __init__(self, sim, bus, store=None, min_gain_s=5.0, min_factor=0.05):
        self.sim, self.G = sim, sim.G
        self.min_gain_s, self.min_factor = min_gain_s, min_factor
        self.store = store or SegmentStateStore(bus)     # created first, so state is updated first
        self.diverted = defaultdict(set)                 # edge -> ids of vehicles moved off it
        self.log = []                                    # one record per event handled
        bus.subscribe(C.HAZARD_CONFIRMED, self.on_confirmed)
        bus.subscribe(C.HAZARD_CLEARED, self.on_cleared)

    # ---- event handlers -------------------------------------------------------------
    def on_confirmed(self, ev):
        t0 = time.perf_counter()
        edge = as_edge(ev.payload["edge"])
        if not self.G.has_edge(*edge):
            return
        factor = max(float(ev.payload["speed_factor"]), self.min_factor)
        self.G.edges[edge]["weight"] = self.G.edges[edge]["base_time"] / factor
        n, moved, gain = self._replan(self._vehicles_ahead(edge), edge)
        self._record("confirmed", edge, t0, n, moved, gain)

    def on_cleared(self, ev):
        t0 = time.perf_counter()
        edge = as_edge(ev.payload["edge"])
        if not self.G.has_edge(*edge):
            return
        self.G.edges[edge]["weight"] = self.G.edges[edge]["base_time"]
        ids = self.diverted.pop(edge, set())
        vehicles = [v for v in self.sim.vehicles if v.id in ids and not v.done]
        n, moved, gain = self._replan(vehicles, edge, track=False)
        self._record("cleared", edge, t0, n, moved, gain)

    # ---- helpers --------------------------------------------------------------------
    def _future(self, v):
        """Nodes still to visit after the edge the vehicle is on (that edge is committed)."""
        return v.route[v.i + 1:]

    def _cost(self, path):
        return sum(self.G.edges[a, b]["weight"] for a, b in zip(path, path[1:]))

    def _vehicles_ahead(self, edge):
        out = []
        for v in self.sim.vehicles:
            if not v.done and edge in zip(self._future(v), self._future(v)[1:]):
                out.append(v)
        return out

    def _replan(self, vehicles, edge, track=True):
        moved, gain_total = 0, 0.0
        for v in vehicles:
            old = self._future(v)
            new = nx.shortest_path(self.G, old[0], old[-1], weight="weight")
            gain = self._cost(old) - self._cost(new)
            if new != old and gain >= self.min_gain_s:
                self.sim.reroute(v)                      # same shortest path, applied to the route
                moved += 1
                gain_total += gain
                if track:
                    self.diverted[edge].add(v.id)
        return len(vehicles), moved, gain_total

    def _record(self, kind, edge, t0, checked, moved, gain):
        self.log.append(dict(kind=kind, edge=edge, sim_t=self.sim.t, vehicles_checked=checked,
                             vehicles_rerouted=moved, est_gain_s=round(gain, 1),
                             compute_ms=round((time.perf_counter() - t0) * 1000, 2)))
