"""Temporal consensus: turn noisy per-frame detections into confirmed / cleared hazards.

For every (road segment, hazard type) the last N observations are kept.
    none       --(present in >= K of N)-->  confirmed   publishes HAZARD_CONFIRMED
    confirmed  --(absent  in >= clear_k of N)-->  clearing    publishes HAZARD_CLEARING
    clearing   --(present in >= K of N)-->  confirmed   (hazard is back)
    clearing   --(still absent AND traffic recovered)-->  clear   publishes HAZARD_CLEARED
Clearing is deliberately stricter than confirming (clear_k defaults to N = every recent observation
empty): a detector with 70-85% recall misses a real hazard in several frames now and then, and
that must not be mistaken for "it is gone".
If nobody has driven the segment (no speed data, because traffic was diverted away), the vision
evidence alone must hold for `hold_s` seconds before the hazard is cleared.

Feed it with observe(edge, hazards, t): one call per analysed frame/check, hazards = the Hazard
objects the vision pipeline found for that segment (an empty list is a real observation: "nothing
there").
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from src.common import config as C
from src.state.segment_state import as_edge
from src.vision.hazards import Hazard


@dataclass
class _Track:
    window: deque
    status: str = "none"
    clearing_since: float | None = None


class HazardConsensus:
    def __init__(self, bus, k=C.CONSENSUS_K, n=C.CONSENSUS_N, speed_status=None, hold_s=60.0,
                 clear_k=None):
        self.bus, self.k, self.n = bus, k, n
        self.clear_k = n if clear_k is None else clear_k
        self.speed_status = speed_status      # callable(edge, now) -> True / False / None
        self.hold_s = hold_s
        self.tracks: dict[tuple, _Track] = {}

    def observe(self, edge, hazards, t):
        edge = as_edge(edge)
        best = {}
        for h in hazards:
            if h.type not in best or h.conf > best[h.type].conf:
                best[h.type] = h
        types = set(best) | {ty for (e, ty) in self.tracks if e == edge}
        for ty in types:
            tr = self.tracks.setdefault((edge, ty), _Track(deque(maxlen=self.n)))
            tr.window.append(best.get(ty))
            self._update(edge, ty, tr, t)

    def _update(self, edge, ty, tr, t):
        present = [h for h in tr.window if h is not None]
        absent = len(tr.window) - len(present)
        if tr.status == "none":
            if len(present) >= self.k:
                self._confirm(edge, ty, tr, present, t)
            elif not present:
                del self.tracks[(edge, ty)]
        elif tr.status == "confirmed":
            if absent >= self.clear_k:
                tr.status, tr.clearing_since = "clearing", t
                self.bus.publish(C.HAZARD_CLEARING, edge=edge, type=ty, t=t)
        elif tr.status == "clearing":
            if len(present) >= self.k:
                self._confirm(edge, ty, tr, present, t)
            elif absent >= self.clear_k:
                ok = self.speed_status(edge, t) if self.speed_status else None
                if ok is True or (ok is None and t - tr.clearing_since >= self.hold_s):
                    self.bus.publish(C.HAZARD_CLEARED, edge=edge, type=ty, t=t)
                    del self.tracks[(edge, ty)]

    def _confirm(self, edge, ty, tr, present, t):
        tr.status, tr.clearing_since = "confirmed", None
        severity = sum(h.severity for h in present) / len(present)
        conf = sum(h.conf for h in present) / len(present)
        speed_factor = Hazard(ty, present[-1].box, conf, severity).speed_factor
        self.bus.publish(C.HAZARD_CONFIRMED, edge=edge, type=ty, severity=severity,
                         speed_factor=speed_factor, t=t,
                         confidence=conf * len(present) / len(tr.window))
