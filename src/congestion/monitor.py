"""Congestion detection from vehicle GPS speeds (rolling average per road segment).

GPS event in -> if the segment's average speed stays below CONGESTION_RATIO x free flow for
`sustain_s`, publish CONGESTION_DETECTED and VISION_CHECK_REQUESTED (once per `cooldown_s`).
Also answers "has traffic recovered on this segment?" for the clearance check.
"""
from __future__ import annotations

from collections import defaultdict, deque

from src.common import config as C
from src.state.segment_state import as_edge


class CongestionMonitor:
    def __init__(self, bus, G, window_s=C.CONGESTION_WINDOW, ratio=C.CONGESTION_RATIO,
                 sustain_s=5.0, min_samples=3, cooldown_s=60.0):
        self.bus, self.G = bus, G
        self.window_s, self.ratio = window_s, ratio
        self.sustain_s, self.min_samples, self.cooldown_s = sustain_s, min_samples, cooldown_s
        self.samples = defaultdict(deque)     # edge -> (t, speed)
        self.low_since = {}                   # edge -> time speed first dropped below the limit
        self.last_trigger = {}
        bus.subscribe(C.GPS, self.on_gps)

    def avg_speed(self, edge, now):
        """Average speed over the last window, or None if there are too few samples."""
        q = self.samples.get(as_edge(edge))
        if not q:
            return None
        recent = [s for t, s in q if now - t <= self.window_s]
        return sum(recent) / len(recent) if len(recent) >= self.min_samples else None

    def speed_status(self, edge, now, recovered_ratio=0.8):
        """True = traffic recovered, False = still slow, None = no data (nobody drove it)."""
        avg = self.avg_speed(edge, now)
        if avg is None:
            return None
        return avg >= recovered_ratio * self.G.edges[as_edge(edge)]["free_flow"]

    def on_gps(self, ev):
        p = ev.payload
        edge, t = as_edge(p["edge"]), p["t"]
        q = self.samples[edge]
        q.append((t, p["speed"]))
        while q and t - q[0][0] > self.window_s:
            q.popleft()
        avg = self.avg_speed(edge, t)
        if avg is None:
            return
        if avg < self.ratio * self.G.edges[edge]["free_flow"]:
            since = self.low_since.setdefault(edge, t)
            if t - since >= self.sustain_s and t - self.last_trigger.get(edge, -1e9) >= self.cooldown_s:
                self.last_trigger[edge] = t
                self.bus.publish(C.CONGESTION_DETECTED, edge=edge, avg_speed=avg, t=t)
                self.bus.publish(C.VISION_CHECK_REQUESTED, edge=edge, reason="congestion", t=t)
        else:
            self.low_since.pop(edge, None)
