"""Common hazard format shared by every detector, plus per-type routing/decay profiles.

Every detector (pothole, speed bump, animal, stopped vehicle) returns a list of
`Hazard` objects, so consensus, state store and routing never need to know which
model produced them.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

POTHOLE = "pothole"
SPEED_BUMP = "speed_bump"
ANIMAL = "animal"
STOPPED_VEHICLE = "stopped_vehicle"
HAZARD_TYPES = (POTHOLE, SPEED_BUMP, ANIMAL, STOPPED_VEHICLE)

# Placeholder values, to be tuned and ablated later (same spirit as config.py).
#   max_slowdown : fraction of free-flow speed lost when severity = 1.0
#   persistent   : True  = stays until a fresh vision check clears it
#                  False = transient, expected to move on by itself
#   half_life_s  : severity half-life used by the fallback/decay module
HAZARD_PROFILE = {
    POTHOLE:         {"max_slowdown": 0.70, "persistent": True,  "half_life_s": 7 * 24 * 3600},
    SPEED_BUMP:      {"max_slowdown": 0.40, "persistent": True,  "half_life_s": 30 * 24 * 3600},
    ANIMAL:          {"max_slowdown": 0.80, "persistent": False, "half_life_s": 120},
    STOPPED_VEHICLE: {"max_slowdown": 0.90, "persistent": False, "half_life_s": 600},
}


@dataclass
class Hazard:
    type: str
    box: tuple                    # (x1, y1, x2, y2) in pixels
    conf: float                   # detector confidence 0..1
    severity: float               # 0..1, how much it should slow traffic
    source: str = "own_cam"       # "own_cam" or "nearby_vehicle"
    track_id: int | None = None   # set by the tracker where one is used
    ts: float = field(default_factory=time.time)
    extra: dict = field(default_factory=dict)   # e.g. dip_pct, label

    def __post_init__(self):
        if self.type not in HAZARD_TYPES:
            raise ValueError(f"unknown hazard type: {self.type!r}")
        self.severity = float(min(1.0, max(0.0, self.severity)))
        self.box = tuple(int(round(float(v))) for v in self.box)
        self.conf = float(self.conf)

    @property
    def speed_factor(self) -> float:
        """Multiplier on free-flow speed. Matches TrafficSim.inject_hazard(edge, factor)."""
        slow = HAZARD_PROFILE[self.type]["max_slowdown"]
        return max(0.05, 1.0 - slow * self.severity)

    def to_payload(self) -> dict:
        """Plain dict for EventBus.publish(HAZARD_CONFIRMED, **payload)."""
        return asdict(self)


def segment_speed_factor(hazards) -> float:
    """Several hazards on one road segment: the worst one decides."""
    return min((h.speed_factor for h in hazards), default=1.0)


def decayed_severity(hazard_type: str, severity: float, age_s: float) -> float:
    """Severity of a hazard nobody has re-checked for `age_s` seconds."""
    half_life = HAZARD_PROFILE[hazard_type]["half_life_s"]
    return severity * 0.5 ** (max(0.0, age_s) / half_life)


def blocking_severity(box, frame_wh, full_area_frac=0.10, base=0.3) -> float:
    """How much an object blocks the ego lane: 0 at the frame edge, 1 when big and central.

    Used for animals and stopped vehicles, where depth gives no useful signal.
    """
    w, h = frame_wh
    x1, y1, x2, y2 = [float(v) for v in box]
    cx = (x1 + x2) / 2.0
    lane_score = max(0.0, 1.0 - abs(cx - w / 2.0) / (0.5 * w))
    area_frac = max(0.0, (x2 - x1)) * max(0.0, (y2 - y1)) / float(w * h)
    size_score = min(1.0, area_frac / full_area_frac)
    return lane_score * (base + (1.0 - base) * size_score)


# ---- adapters for the depth-based hazards (pothole, speed bump) ----------------

def pothole_hazards(results, source="own_cam"):
    """Convert depth_severity.analyse_potholes(...) output to Hazards."""
    return [
        Hazard(POTHOLE, r["box"], r["conf"], r["severity"], source,
               extra={"dip_pct": r["dip_pct"]})
        for r in results
    ]


def bump_hazards(frame_bgr, boxes_xyxy, confs, source="own_cam", rise_scale=0.20):
    """Speed bumps: same depth residual as potholes, but looking for a RISE (positive residual).

    rise_scale mirrors depth_scale in severity(); it is NOT validated on real bumps yet.
    """
    import numpy as np
    from src.depth_severity import depth_map, depth_residual

    if len(boxes_xyxy) == 0:
        return []
    resid = depth_residual(depth_map(frame_bgr))
    h, w = frame_bgr.shape[:2]
    out = []
    for b, c in zip(boxes_xyxy, confs):
        x1, y1, x2, y2 = [int(v) for v in b]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        rise = max(0.0, float(np.percentile(resid[y1:y2, x1:x2], 80)))
        out.append(Hazard(SPEED_BUMP, (x1, y1, x2, y2), c, min(1.0, rise / rise_scale),
                          source, extra={"rise_pct": rise * 100.0}))
    return out
