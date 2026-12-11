"""TrafficSim with reproducible speed noise, so runs with and without the system are comparable."""
from src.common import config as C
from src.sim.traffic_sim import TrafficSim


def _noise(seed, vid, t):
    """Deterministic 0.9-1.0 speed noise that depends only on (seed, vehicle, second)."""
    x = ((seed + 1) * 73856093) ^ (vid * 19349663) ^ (t * 83492791)
    x = ((x ^ (x >> 13)) * 1274126177) & 0xFFFFFFFF
    return 0.9 + 0.1 * ((x ^ (x >> 16)) & 0xFFFF) / 65535.0


class PairedSim(TrafficSim):
    """Each vehicle's noise is fixed per (seed, vehicle, second): a run with the system and a run
    without it then differ only because of what the system did, not because of luck."""

    def __init__(self, *args, noise_seed=0, **kw):
        super().__init__(*args, **kw)
        self.noise_seed = noise_seed

    def step(self, dt=1.0):
        self.t += dt
        for v in self.vehicles:
            if v.done:
                continue
            e = v.edge
            speed = (self.G.edges[e]["free_flow"] * self.hazards.get(e, 1.0)
                     * _noise(self.noise_seed, v.id, int(self.t)))
            v.pos += speed * dt
            if v.pos >= self.G.edges[e]["length"]:
                v.pos, v.i = 0.0, v.i + 1
                if v.i + 1 >= len(v.route):
                    v.done = True
            self.bus.publish(C.GPS, vehicle=v.id, edge=e, speed=speed, t=self.t)
