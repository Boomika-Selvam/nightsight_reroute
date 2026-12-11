"""Stand-in for camera + detector inside the simulator.

The simulator has no pictures, so on VISION_CHECK_REQUESTED this produces synthetic detections
from the ground truth with a configurable miss rate and false-alarm rate. Set recall and fp_rate
from your REAL measured numbers (video evaluation) so the simulation is parametrised by reality.

Limitation to state in the paper: false alarms here are independent from frame to frame; real
ones (a shadow, a painted patch) tend to persist, which is harder for consensus to filter.
"""
from __future__ import annotations

import random

from src.common import config as C
from src.vision.hazards import HAZARD_TYPES, Hazard


class SimVision:
    def __init__(self, bus, consensus, truth, recall=0.85, fp_rate=0.02, frames=5,
                 frame_gap_s=0.5, severity_noise=0.1, seed=1):
        self.consensus, self.truth = consensus, truth          # truth: edge -> (type, severity)
        self.recall, self.fp_rate, self.frames = recall, fp_rate, frames
        self.gap, self.noise = frame_gap_s, severity_noise
        self.rng = random.Random(seed)
        self.last_obs = {}                                      # edge -> time of latest frame
        bus.subscribe(C.VISION_CHECK_REQUESTED, self.on_check)

    def one_frame(self, edge):
        found = []
        if edge in self.truth and self.rng.random() < self.recall:
            ty, sev = self.truth[edge]
            found.append(Hazard(ty, (0, 0, 10, 10), self.rng.uniform(0.5, 0.95),
                                sev + self.rng.gauss(0, self.noise)))
        if self.rng.random() < self.fp_rate:
            found.append(Hazard(self.rng.choice(HAZARD_TYPES), (0, 0, 10, 10),
                                self.rng.uniform(0.3, 0.6), self.rng.uniform(0.3, 0.9)))
        return found

    def on_check(self, ev):
        edge, t = ev.payload["edge"], ev.payload["t"]
        t = max(t, self.last_obs.get(edge, -1e9) + self.gap)    # frames of one segment stay in time order
        for k in range(self.frames):
            self.last_obs[edge] = t + k * self.gap
            self.consensus.observe(edge, self.one_frame(edge), t + k * self.gap)
