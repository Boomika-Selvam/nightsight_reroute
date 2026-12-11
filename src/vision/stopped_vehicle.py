"""Stopped-vehicle hazards: COCO YOLO + tracker + a stationary-for-N-seconds rule.

The rule has three behaviours, because a dashcam is usually moving:
  * ego_speed is None  -> fixed camera: image-stationary is enough.
  * ego_speed < min    -> ego is (nearly) stopped, so image-stationary says nothing
                          (queue at a light, or a breakdown). No hazard is raised;
                          leave it to the congestion module.
  * ego_speed >= min   -> ego is moving: the vehicle must stay in place in the image
                          AND grow, which means it is not moving with traffic.
"""
from __future__ import annotations

import math
from collections import deque

from src.vision.hazards import STOPPED_VEHICLE, Hazard, blocking_severity

# COCO class ids: car, motorcycle, bus, truck
COCO_VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class StationaryMonitor:
    """Pure logic, no model: feed it one box per track per frame."""

    def __init__(self, window_s=5.0, max_shift=0.5, min_growth=0.10, min_ego_speed=3.0):
        self.window_s = window_s
        self.max_shift = max_shift        # allowed centre drift, in box widths
        self.min_growth = min_growth      # required box-height growth when ego moves
        self.min_ego_speed = min_ego_speed  # m/s
        self._hist = {}                   # track id -> deque[(t, cx, cy, bw, bh)]

    def update(self, tid, t, box, ego_speed=None) -> bool:
        x1, y1, x2, y2 = [float(v) for v in box]
        hist = self._hist.setdefault(tid, deque())
        hist.append((t, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
        while hist and t - hist[0][0] > self.window_s:
            hist.popleft()
        self._drop_stale(t)

        if len(hist) < 2 or hist[-1][0] - hist[0][0] < 0.8 * self.window_s:
            return False                  # not watched for long enough yet
        (_, cx0, cy0, _, bh0), (_, cx1, cy1, _, bh1) = hist[0], hist[-1]
        mean_bw = sum(p[3] for p in hist) / len(hist)
        if math.hypot(cx1 - cx0, cy1 - cy0) / max(mean_bw, 1e-6) > self.max_shift:
            return False                  # it is moving in the image
        if ego_speed is None:
            return True
        if ego_speed < self.min_ego_speed:
            return False
        return (bh1 / max(bh0, 1e-6) - 1.0) >= self.min_growth

    def _drop_stale(self, t):
        for tid in [k for k, h in self._hist.items() if t - h[-1][0] > self.window_s]:
            del self._hist[tid]


class StoppedVehicleDetector:
    def __init__(self, weights="yolov8n.pt", conf=0.35, imgsz=640, device="cpu",
                 min_severity=0.15, monitor=None):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf, self.imgsz, self.device = conf, imgsz, device
        self.min_severity = min_severity
        self.monitor = monitor or StationaryMonitor()

    def process(self, frame_bgr, t, ego_speed=None, source="own_cam"):
        """Call once per frame, in time order. t = seconds. Run at >= 5 fps: the tracker
        loses IDs when frames are sampled too sparsely."""
        r = self.model.track(frame_bgr, persist=True, tracker="bytetrack.yaml",
                             classes=list(COCO_VEHICLES), conf=self.conf, imgsz=self.imgsz,
                             device=self.device, verbose=False)[0]
        if r.boxes is None or r.boxes.id is None:
            return []
        h, w = frame_bgr.shape[:2]
        hazards = []
        for box, c, tid, k in zip(r.boxes.xyxy.cpu().numpy(),
                                  r.boxes.conf.cpu().numpy(),
                                  r.boxes.id.cpu().numpy(),
                                  r.boxes.cls.cpu().numpy()):
            if not self.monitor.update(int(tid), t, box, ego_speed):
                continue
            sev = blocking_severity(box, (w, h))
            if sev >= self.min_severity:
                hazards.append(Hazard(
                    STOPPED_VEHICLE, box, float(c), sev, source, track_id=int(tid),
                    extra={"label": COCO_VEHICLES.get(int(k), "vehicle")},
                ))
        return hazards
