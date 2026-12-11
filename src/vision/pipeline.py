"""One call per frame -> every hazard type, all in the common Hazard format.

    pipe = VisionPipeline(enhance=make_bgr_enhancer())      # enhance=None to skip Zero-DCE
    hazards = pipe.process(frame_bgr, t_seconds, ego_speed=10.0)

Order inside process(): Zero-DCE -> pothole model (+ depth) -> speed-bump model (+ depth)
-> animals -> stopped vehicles. Call it with frames in time order (the vehicle tracker needs that).
"""
from __future__ import annotations

import cv2
import numpy as np

from src.vision.animal_detector import AnimalDetector
from src.vision.hazards import (ANIMAL, POTHOLE, SPEED_BUMP, STOPPED_VEHICLE, Hazard,
                                bump_hazards, pothole_hazards)
from src.vision.stopped_vehicle import StoppedVehicleDetector

COLORS = {POTHOLE: (0, 0, 255), SPEED_BUMP: (255, 0, 255),
          ANIMAL: (0, 165, 255), STOPPED_VEHICLE: (0, 255, 255)}


def make_bgr_enhancer():
    """Zero-DCE as a function(frame_bgr) -> frame_bgr of the same size (same as app.py)."""
    from PIL import Image
    from src.vision.enhance import LowLightEnhancer
    enh = LowLightEnhancer()

    def enhance_bgr(frame_bgr):
        h, w = frame_bgr.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        out = cv2.cvtColor(np.array(enh.enhance(pil)), cv2.COLOR_RGB2BGR)
        return out if out.shape[:2] == (h, w) else cv2.resize(out, (w, h))

    return enhance_bgr


class VisionPipeline:
    def __init__(self, pothole_weights="models/pothole_best.pt",
                 bump_weights="models/speedbump_best.pt", coco_weights="yolov8n.pt",
                 enhance=None, use_depth=True, imgsz=640, pothole_conf=0.35, bump_conf=0.25,
                 min_dip_pct=5.0, device="cpu"):
        from ultralytics import YOLO
        self.pothole_model = YOLO(pothole_weights)
        self.bump_model = YOLO(bump_weights)
        self.animals = AnimalDetector(coco_weights, imgsz=imgsz, device=device)
        self.vehicles = StoppedVehicleDetector(coco_weights, imgsz=imgsz, device=device)
        self.enhance, self.use_depth = enhance, use_depth
        self.imgsz, self.device = imgsz, device
        self.pothole_conf, self.bump_conf = pothole_conf, bump_conf
        self.min_dip_pct = min_dip_pct      # potholes shallower than this are ignored

    def _boxes(self, model, view, conf):
        r = model.predict(view, imgsz=self.imgsz, conf=conf, device=self.device, verbose=False)[0]
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()

    def process(self, frame_bgr, t, ego_speed=None, source="own_cam"):
        view = self.enhance(frame_bgr) if self.enhance else frame_bgr
        found = []

        boxes, confs = self._boxes(self.pothole_model, view, self.pothole_conf)
        if len(boxes):
            if self.use_depth:
                from src.depth_severity import analyse_potholes
                res = analyse_potholes(view, boxes, confs, self.min_dip_pct)
                found += pothole_hazards([r for r in res if r["flagged"]], source)
            else:
                found += [Hazard(POTHOLE, b, c, 0.5, source) for b, c in zip(boxes, confs)]

        boxes, confs = self._boxes(self.bump_model, view, self.bump_conf)
        if len(boxes):
            if self.use_depth:
                found += bump_hazards(view, boxes, confs, source)
            else:
                found += [Hazard(SPEED_BUMP, b, c, 0.5, source) for b, c in zip(boxes, confs)]

        found += self.animals.detect(view, source)
        found += self.vehicles.process(view, t, ego_speed, source)

        for h in found:
            h.extra["t"] = round(float(t), 2)
        return found


def draw_hazards(frame_bgr, hazards):
    out = frame_bgr.copy()
    for h in hazards:
        x1, y1, x2, y2 = h.box
        col = COLORS[h.type]
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        cv2.putText(out, f"{h.type} {h.severity:.2f}", (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    return out
