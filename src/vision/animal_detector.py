"""Stray-animal hazards from a COCO-pretrained YOLO (no training needed to start)."""
from __future__ import annotations

from src.vision.hazards import ANIMAL, Hazard, blocking_severity

# COCO class ids that matter on Indian roads
COCO_ANIMALS = {16: "dog", 17: "horse", 18: "sheep", 19: "cow"}


class AnimalDetector:
    def __init__(self, weights="yolov8n.pt", conf=0.30, imgsz=640, device="cpu", classes=None):
        """classes=None uses COCO_ANIMALS. After fine-tuning on a single 'animal' class,
        pass classes=[0] and labels={0: 'animal'} handling below still works."""
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf, self.imgsz, self.device = conf, imgsz, device
        self.classes = list(COCO_ANIMALS) if classes is None else list(classes)

    def detect(self, frame_bgr, source="own_cam"):
        r = self.model.predict(frame_bgr, imgsz=self.imgsz, conf=self.conf,
                               classes=self.classes, device=self.device, verbose=False)[0]
        h, w = frame_bgr.shape[:2]
        hazards = []
        for box, c, k in zip(r.boxes.xyxy.cpu().numpy(),
                             r.boxes.conf.cpu().numpy(),
                             r.boxes.cls.cpu().numpy()):
            hazards.append(Hazard(
                ANIMAL, box, float(c), blocking_severity(box, (w, h)), source,
                extra={"label": COCO_ANIMALS.get(int(k), "animal")},
            ))
        return hazards
