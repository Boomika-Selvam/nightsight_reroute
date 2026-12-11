"""Pipeline wiring test with fake models (no weights, no torch needed)."""
import sys
import types

import numpy as np


class _T:
    def __init__(self, a): self.a = np.array(a)
    def cpu(self): return self
    def numpy(self): return self.a


class _Boxes:
    def __init__(self, xyxy, conf, cls=None, ids=None):
        self.xyxy, self.conf = _T(xyxy), _T(conf)
        self.cls = _T(cls if cls is not None else [0] * len(conf))
        self.id = None if ids is None else _T(ids)


class _R:
    def __init__(self, b): self.boxes = b


class FakeYOLO:
    def __init__(self, weights): self.w, self.n = str(weights), 0

    def predict(self, frame, **kw):
        if "pothole" in self.w:
            return [_R(_Boxes([[100, 300, 200, 360]], [0.8]))]
        if "speedbump" in self.w:
            return [_R(_Boxes([[300, 350, 600, 420]], [0.7]))]
        return [_R(_Boxes([[400, 200, 500, 450]], [0.9], [19]))]      # a cow

    def track(self, frame, **kw):
        self.n += 1
        g = self.n * 2
        return [_R(_Boxes([[400 - g, 200 - g, 600 + g, 500 + g]], [0.9], [2], [7]))]


def _install_fakes(monkeypatch):
    ul = types.ModuleType("ultralytics"); ul.YOLO = FakeYOLO
    ds = types.ModuleType("src.depth_severity")
    ds.analyse_potholes = lambda f, b, c, thr: [
        {"box": tuple(x), "conf": float(y), "dip_pct": 12.0, "severity": 0.8, "flagged": True}
        for x, y in zip(b, c)]
    ds.depth_map = lambda f: np.zeros(f.shape[:2], np.float32)
    ds.depth_residual = lambda d: np.full(d.shape, 0.10, np.float32)
    monkeypatch.setitem(sys.modules, "ultralytics", ul)
    monkeypatch.setitem(sys.modules, "src.depth_severity", ds)


def test_all_four_hazard_types(monkeypatch):
    _install_fakes(monkeypatch)
    from src.vision.pipeline import VisionPipeline, draw_hazards
    pipe = VisionPipeline()
    frame = np.zeros((600, 1000, 3), np.uint8)
    seen = set()
    for i in range(14):
        hz = pipe.process(frame, i * 0.5, ego_speed=10.0)
        seen |= {h.type for h in hz}
        assert all("t" in h.extra for h in hz)
    assert seen == {"pothole", "speed_bump", "animal", "stopped_vehicle"}
    assert draw_hazards(frame, hz).shape == frame.shape


def test_without_depth_uses_flat_severity(monkeypatch):
    _install_fakes(monkeypatch)
    from src.vision.pipeline import VisionPipeline
    hz = VisionPipeline(use_depth=False).process(np.zeros((600, 1000, 3), np.uint8), 0.0)
    flat = [h for h in hz if h.type in ("pothole", "speed_bump")]
    assert len(flat) == 2 and all(h.severity == 0.5 for h in flat)


def test_enhancer_is_applied(monkeypatch):
    _install_fakes(monkeypatch)
    from src.vision.pipeline import VisionPipeline
    calls = []
    VisionPipeline(enhance=lambda f: calls.append(1) or f).process(np.zeros((60, 100, 3), np.uint8), 0.0)
    assert calls == [1]
