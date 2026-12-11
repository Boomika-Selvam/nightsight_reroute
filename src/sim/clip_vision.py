"""A real video clip acting as the camera of one road segment inside the simulator.

On VISION_CHECK_REQUESTED for that segment, the next few frames of the clip are run through the
REAL vision pipeline and the hazards found go to the consensus module. The clip only advances
when it is checked (it loops at the end). Wall-clock time spent in vision is recorded per check,
which is the real detection latency of your system.
"""
from __future__ import annotations

import time

from src.common import config as C
from src.state.segment_state import as_edge


class ClipFeed:
    def __init__(self, path, fps=5.0):
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Could not open {path}")
        self.src_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.step = max(1, round(self.src_fps / fps))
        self.fps, self.idx = fps, 0

    def next_frame(self):
        """Next analysed frame (about `fps` per second of footage); loops at the end."""
        for _ in range(2):
            for _ in range(self.step - 1):
                if not self.cap.grab():
                    break
            ok, frame = self.cap.read()
            if ok:
                return frame
            self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, 0)
        raise RuntimeError("Could not read any frame from the clip")


class ClipVision:
    def __init__(self, bus, consensus, pipeline, feed, hazard_edge, active=lambda: True,
                 frames=5, frame_gap_s=0.2, ego_speed=None):
        self.consensus, self.pipeline, self.feed = consensus, pipeline, feed
        self.edge, self.active = as_edge(hazard_edge), active
        self.frames, self.gap, self.ego = frames, frame_gap_s, ego_speed
        self.feed_t = 0.0               # continuous clock for the tracker, even when the clip loops
        self.last_obs = -1e9
        self.wall_s = []                # wall-clock seconds spent per check
        bus.subscribe(C.VISION_CHECK_REQUESTED, self.on_check)

    def on_check(self, ev):
        edge, t = as_edge(ev.payload["edge"]), ev.payload["t"]
        t = max(t, self.last_obs + self.gap)
        w0 = time.perf_counter()
        for k in range(self.frames):
            hazards = []
            if edge == self.edge and self.active():
                hazards = self.pipeline.process(self.feed.next_frame(), self.feed_t, ego_speed=self.ego)
                self.feed_t += 1.0 / self.feed.fps
            self.last_obs = t + k * self.gap
            self.consensus.observe(edge, hazards, self.last_obs)
        self.wall_s.append(time.perf_counter() - w0)
