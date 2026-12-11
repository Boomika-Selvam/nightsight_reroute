import pytest

from src.common import config as C
from src.common.events import EventBus
from src.congestion.monitor import CongestionMonitor
from src.consensus.consensus import HazardConsensus
from src.sim.road_graph import build_grid
from src.vision.hazards import ANIMAL, POTHOLE, Hazard

E = ((0, 1), (0, 2))


def H(ty=POTHOLE, sev=0.8, conf=0.8):
    return Hazard(ty, (0, 0, 10, 10), conf, sev)


def collect(bus, *types):
    got = []
    for ty in types:
        bus.subscribe(ty, lambda ev, ty=ty: got.append((ty, ev.payload)))
    return got


def feed(cons, bus, pattern, t0=0.0, gap=1.0, **kw):
    for i, p in enumerate(pattern):
        cons.observe(E, [H(**kw)] if p else [], t0 + i * gap)
        bus.drain()


def test_confirms_only_after_k_of_n():
    bus = EventBus(); got = collect(bus, C.HAZARD_CONFIRMED)
    cons = HazardConsensus(bus, k=3, n=5)
    feed(cons, bus, [1, 0, 1])
    assert got == []                                  # two sightings are not enough
    feed(cons, bus, [1], t0=3)
    assert len(got) == 1
    p = got[0][1]
    assert p["type"] == POTHOLE and p["speed_factor"] < 1.0 and 0 < p["confidence"] <= 1
    feed(cons, bus, [1, 1], t0=4)
    assert len(got) == 1                              # no duplicates


def test_isolated_false_alarm_never_confirms():
    bus = EventBus(); got = collect(bus, C.HAZARD_CONFIRMED)
    cons = HazardConsensus(bus)
    feed(cons, bus, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    assert got == [] and cons.tracks == {}


def test_clearing_then_cleared_when_speed_recovers():
    bus = EventBus(); got = collect(bus, C.HAZARD_CONFIRMED, C.HAZARD_CLEARING, C.HAZARD_CLEARED)
    cons = HazardConsensus(bus, speed_status=lambda e, t: True)
    feed(cons, bus, [1, 1, 1])
    feed(cons, bus, [0, 0, 0, 0], t0=3)
    assert [k for k, _ in got] == [C.HAZARD_CONFIRMED]          # 3 misses in a row are not enough
    feed(cons, bus, [0], t0=7)
    assert [k for k, _ in got] == [C.HAZARD_CONFIRMED, C.HAZARD_CLEARING]
    feed(cons, bus, [0], t0=8)
    assert [k for k, _ in got] == [C.HAZARD_CONFIRMED, C.HAZARD_CLEARING, C.HAZARD_CLEARED]


def test_missed_detections_do_not_clear_a_real_hazard():
    bus = EventBus(); got = collect(bus, C.HAZARD_CLEARING)
    cons = HazardConsensus(bus, speed_status=lambda e, t: True)
    feed(cons, bus, [1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0])   # detector misses a lot, hazard is there
    assert got == []


def test_stays_in_clearing_while_traffic_is_still_slow():
    bus = EventBus(); got = collect(bus, C.HAZARD_CLEARING, C.HAZARD_CLEARED)
    cons = HazardConsensus(bus, speed_status=lambda e, t: False)
    feed(cons, bus, [1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    assert [k for k, _ in got] == [C.HAZARD_CLEARING]


def test_no_speed_data_needs_hold_time():
    bus = EventBus(); got = collect(bus, C.HAZARD_CLEARED)
    cons = HazardConsensus(bus, speed_status=lambda e, t: None, hold_s=30)
    feed(cons, bus, [1, 1, 1, 0, 0, 0, 0, 0, 0, 0], gap=1.0)
    assert got == []
    feed(cons, bus, [0], t0=60)
    assert len(got) == 1


def test_hazard_returning_during_clearing_reconfirms():
    bus = EventBus(); got = collect(bus, C.HAZARD_CONFIRMED, C.HAZARD_CLEARING)
    cons = HazardConsensus(bus, speed_status=lambda e, t: False)
    feed(cons, bus, [1, 1, 1, 0, 0, 0, 0, 0])
    feed(cons, bus, [1, 1, 1], t0=8)
    assert [k for k, _ in got] == [C.HAZARD_CONFIRMED, C.HAZARD_CLEARING, C.HAZARD_CONFIRMED]


def test_types_are_tracked_separately():
    bus = EventBus(); got = collect(bus, C.HAZARD_CONFIRMED)
    cons = HazardConsensus(bus)
    for i in range(3):
        cons.observe(E, [H(POTHOLE), H(ANIMAL)], i); bus.drain()
    assert {p["type"] for _, p in got} == {POTHOLE, ANIMAL}


def gps(bus, speed, t0, n, edge=E, gap=1.0):
    for i in range(n):
        bus.publish(C.GPS, vehicle=0, edge=edge, speed=speed, t=t0 + i * gap)
        bus.drain()


def test_congestion_detected_once_then_cooldown():
    G, bus = build_grid(4), EventBus()
    got = collect(bus, C.CONGESTION_DETECTED, C.VISION_CHECK_REQUESTED)
    CongestionMonitor(bus, G)
    gps(bus, 2.0, 0, 20)
    assert [k for k, _ in got] == [C.CONGESTION_DETECTED, C.VISION_CHECK_REQUESTED]


def test_normal_traffic_is_quiet():
    G, bus = build_grid(4), EventBus()
    got = collect(bus, C.CONGESTION_DETECTED)
    CongestionMonitor(bus, G)
    gps(bus, 13.0, 0, 30)
    assert got == []


def test_speed_status_true_false_none():
    G, bus = build_grid(4), EventBus()
    mon = CongestionMonitor(bus, G)
    assert mon.speed_status(E, 5) is None
    gps(bus, 2.0, 0, 6)
    assert mon.speed_status(E, 6) is False
    gps(bus, 13.0, 20, 6)
    assert mon.speed_status(E, 26) is True
    assert mon.speed_status(E, 200) is None            # stale samples are ignored
