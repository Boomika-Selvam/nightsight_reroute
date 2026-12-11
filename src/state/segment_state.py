"""Per-road-segment hazard state, kept up to date from the event bus.

    confirmed -> clearing -> clear
Segments nobody has reported about are "clear" by default.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.common import config as C


@dataclass
class SegmentState:
    edge: tuple
    status: str = "clear"            # "clear" | "confirmed" | "clearing"
    hazard_type: str | None = None
    severity: float = 0.0
    speed_factor: float = 1.0
    confidence: float = 0.0
    confirmed_ts: float | None = None
    updated_ts: float | None = None


def as_edge(raw) -> tuple:
    """Edge as ((r1,c1),(r2,c2)) even if it came back from JSON as nested lists."""
    a, b = raw
    return tuple(a), tuple(b)


class SegmentStateStore:
    def __init__(self, bus):
        self.states: dict[tuple, SegmentState] = {}
        bus.subscribe(C.HAZARD_CONFIRMED, self._on_confirmed)
        bus.subscribe(C.HAZARD_CLEARING, self._on_clearing)
        bus.subscribe(C.HAZARD_CLEARED, self._on_cleared)

    def get(self, edge) -> SegmentState:
        return self.states.get(as_edge(edge)) or SegmentState(as_edge(edge))

    def active(self):
        return [s for s in self.states.values() if s.status != "clear"]

    def _on_confirmed(self, ev):
        p, edge = ev.payload, as_edge(ev.payload["edge"])
        s = self.states.setdefault(edge, SegmentState(edge))
        s.status = "confirmed"
        s.hazard_type = p.get("type")
        s.severity = float(p.get("severity", 1.0))
        s.speed_factor = float(p["speed_factor"])
        s.confidence = float(p.get("confidence", 1.0))
        s.confirmed_ts = s.updated_ts = ev.ts

    def _on_clearing(self, ev):
        s = self.states.get(as_edge(ev.payload["edge"]))
        if s and s.status == "confirmed":
            s.status, s.updated_ts = "clearing", ev.ts

    def _on_cleared(self, ev):
        s = self.states.get(as_edge(ev.payload["edge"]))
        if s:
            s.status, s.speed_factor, s.severity = "clear", 1.0, 0.0
            s.hazard_type, s.updated_ts = None, ev.ts
