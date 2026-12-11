import cv2
import numpy as np
import pytest

from src.common import config as C
from src.common.events import EventBus
from src.consensus.consensus import HazardConsensus
from src.sim.clip_vision import ClipFeed, ClipVision
from src.vision.hazards import POTHOLE, Hazard

EDGE = ((0, 1), (0, 2))


@pytest.fixture
def clip(tmp_path):
    p = str(tmp_path / "c.mp4")
    w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(30):
        w.write(np.full((48, 64, 3), i * 8, np.uint8))
    w.release()
    return p


class FakePipeline:
    def __init__(self): self.calls = []
    def process(self, frame, t, ego_speed=None):
        self.calls.append(t)
        return [Hazard(POTHOLE, (0, 0, 10, 10), 0.8, 0.7)]


def test_feed_samples_and_loops(clip):
    feed = ClipFeed(clip, fps=5.0)                      # 10 fps source -> every 2nd frame
    frames = [feed.next_frame() for _ in range(40)]     # more than the clip holds: must loop
    assert len(frames) == 40 and frames[0].shape == (48, 64, 3)


def test_clip_hazard_is_confirmed_through_consensus(clip):
    bus, got = EventBus(), []
    bus.subscribe(C.HAZARD_CONFIRMED, lambda ev: got.append(ev.payload))
    cons = HazardConsensus(bus)
    pipe = FakePipeline()
    cv = ClipVision(bus, cons, pipe, ClipFeed(clip), EDGE)
    bus.publish(C.VISION_CHECK_REQUESTED, edge=EDGE, reason="congestion", t=10.0)
    bus.drain()
    assert len(got) == 1 and got[0]["type"] == POTHOLE and got[0]["edge"] == EDGE
    assert len(pipe.calls) == 5 and pipe.calls == sorted(pipe.calls)
    assert len(cv.wall_s) == 1


def test_other_edges_and_inactive_camera_see_nothing(clip):
    bus, got = EventBus(), []
    bus.subscribe(C.HAZARD_CONFIRMED, lambda ev: got.append(ev.payload))
    cons = HazardConsensus(bus)
    pipe = FakePipeline()
    state = {"on": True}
    ClipVision(bus, cons, pipe, ClipFeed(clip), EDGE, active=lambda: state["on"])
    bus.publish(C.VISION_CHECK_REQUESTED, edge=((3, 3), (3, 2)), t=1.0); bus.drain()
    assert got == [] and pipe.calls == []
    state["on"] = False
    bus.publish(C.VISION_CHECK_REQUESTED, edge=EDGE, t=5.0); bus.drain()
    assert got == [] and pipe.calls == []
