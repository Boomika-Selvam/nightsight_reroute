import pytest

from src.common import config as C
from src.common.events import EventBus
from src.routing.router import HazardRouter, confirm_payload
from src.sim.road_graph import build_grid
from src.sim.traffic_sim import TrafficSim, Vehicle

HAZ = ((0, 1), (0, 2))
ROW = [(0, 0), (0, 1), (0, 2), (0, 3)]


def make(min_gain_s=5.0, i=0):
    G, bus = build_grid(4), EventBus()
    sim = TrafficSim(G, bus, n_vehicles=0)
    v = Vehicle(0, list(ROW)); v.i = i
    sim.vehicles.append(v)
    return G, bus, sim, HazardRouter(sim, bus, min_gain_s=min_gain_s), v


def edges(route):
    return list(zip(route, route[1:]))


def confirm(bus, factor=0.1, edge=HAZ):
    bus.publish(C.HAZARD_CONFIRMED, edge=edge, speed_factor=factor, type="pothole", severity=0.9)
    bus.drain()


def test_hazard_ahead_reroutes_and_raises_weight():
    G, bus, sim, router, v = make()
    base = G.edges[HAZ]["base_time"]
    confirm(bus, 0.1)
    assert G.edges[HAZ]["weight"] == pytest.approx(base / 0.1)
    assert HAZ not in edges(v.route)
    assert v.route[0] == (0, 0) and v.route[-1] == (0, 3)
    assert router.log[0]["vehicles_rerouted"] == 1


def test_vehicle_already_on_hazard_edge_is_not_touched():
    G, bus, sim, router, v = make(i=1)          # currently on (0,1)->(0,2)
    confirm(bus, 0.1)
    assert v.route == ROW
    assert router.log[0]["vehicles_checked"] == 0


def test_small_gain_is_not_worth_switching():
    G, bus, sim, router, v = make(min_gain_s=1000)
    confirm(bus, 0.1)
    assert v.route == ROW


def test_cleared_restores_weight_and_vehicle_switches_back():
    G, bus, sim, router, v = make()
    confirm(bus, 0.1)
    assert HAZ not in edges(v.route)
    bus.publish(C.HAZARD_CLEARED, edge=HAZ)
    bus.drain()
    assert G.edges[HAZ]["weight"] == pytest.approx(G.edges[HAZ]["base_time"])
    assert HAZ in edges(v.route)
    assert router.log[-1]["kind"] == "cleared"


def test_state_store_follows_the_lifecycle():
    G, bus, sim, router, v = make()
    confirm(bus, 0.2)
    s = router.store.get(HAZ)
    assert s.status == "confirmed" and s.speed_factor == 0.2 and s.hazard_type == "pothole"
    bus.publish(C.HAZARD_CLEARING, edge=HAZ); bus.drain()
    assert router.store.get(HAZ).status == "clearing"
    bus.publish(C.HAZARD_CLEARED, edge=HAZ); bus.drain()
    assert router.store.get(HAZ).status == "clear" and router.store.active() == []


def test_unknown_edge_and_json_style_edge_are_safe():
    G, bus, sim, router, v = make()
    confirm(bus, 0.1, edge=((9, 9), (9, 8)))                 # not in the graph
    assert v.route == ROW
    confirm(bus, 0.1, edge=[[0, 1], [0, 2]])                 # lists instead of tuples
    assert HAZ not in edges(v.route)


def test_confirm_payload_from_vision_hazard():
    from src.vision.hazards import STOPPED_VEHICLE, Hazard
    h = Hazard(STOPPED_VEHICLE, (0, 0, 10, 10), 0.9, 1.0)
    p = confirm_payload(HAZ, h, 0.8)
    assert p["speed_factor"] == pytest.approx(0.1) and p["type"] == STOPPED_VEHICLE and p["confidence"] == 0.8
