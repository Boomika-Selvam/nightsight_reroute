import pytest

from src.vision.hazards import (ANIMAL, POTHOLE, STOPPED_VEHICLE, Hazard, blocking_severity,
                                decayed_severity, segment_speed_factor)
from src.vision.stopped_vehicle import StationaryMonitor


def test_hazard_clamps_and_validates():
    h = Hazard(POTHOLE, (1.4, 2.6, 10, 20), 0.9, 1.7)
    assert h.severity == 1.0 and h.box == (1, 3, 10, 20)
    with pytest.raises(ValueError):
        Hazard("meteor", (0, 0, 1, 1), 0.5, 0.5)


def test_speed_factor_and_worst_wins():
    low = Hazard(POTHOLE, (0, 0, 1, 1), 1, 0.0)
    high = Hazard(STOPPED_VEHICLE, (0, 0, 1, 1), 1, 1.0)
    assert low.speed_factor == 1.0
    assert high.speed_factor == pytest.approx(0.1)
    assert segment_speed_factor([low, high]) == pytest.approx(0.1)
    assert segment_speed_factor([]) == 1.0


def test_decay_half_life():
    assert decayed_severity(ANIMAL, 0.8, 120) == pytest.approx(0.4)
    assert decayed_severity(ANIMAL, 0.8, 0) == pytest.approx(0.8)


def test_blocking_severity():
    wh = (1000, 600)
    big_centre = (300, 100, 700, 500)        # 400x400 = 26.7% of frame
    assert blocking_severity(big_centre, wh) == pytest.approx(1.0)
    assert blocking_severity((0, 100, 40, 140), wh) < 0.05      # far left edge
    small_centre = (480, 250, 520, 290)
    assert 0.3 <= blocking_severity(small_centre, wh) < 0.5


def feed(mon, boxes, ego, dt=0.5, tid=1):
    out = False
    for i, b in enumerate(boxes):
        out = mon.update(tid, i * dt, b, ego)
    return out


def test_static_camera_stationary():
    assert feed(StationaryMonitor(), [(100, 100, 200, 200)] * 12, ego=None)


def test_static_camera_moving_vehicle():
    boxes = [(100 + 20 * i, 100, 200 + 20 * i, 200) for i in range(12)]
    assert not feed(StationaryMonitor(), boxes, ego=None)


def test_too_short_history():
    assert not feed(StationaryMonitor(), [(100, 100, 200, 200)] * 3, ego=None)


def test_ego_moving_growing_box_is_stopped_vehicle():
    boxes = [(100 - i, 100 - i, 200 + i, 200 + i) for i in range(12)]   # grows
    assert feed(StationaryMonitor(), boxes, ego=10.0)


def test_ego_moving_constant_box_is_moving_with_traffic():
    assert not feed(StationaryMonitor(), [(100, 100, 200, 200)] * 12, ego=10.0)


def test_ego_stopped_gives_no_hazard():
    boxes = [(100 - i, 100 - i, 200 + i, 200 + i) for i in range(12)]
    assert not feed(StationaryMonitor(), boxes, ego=0.5)


def test_stale_tracks_dropped():
    m = StationaryMonitor()
    m.update(1, 0.0, (0, 0, 10, 10))
    m.update(2, 20.0, (0, 0, 10, 10))
    assert 1 not in m._hist
