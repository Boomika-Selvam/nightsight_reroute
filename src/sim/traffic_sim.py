import random
import networkx as nx
from src.common import config as C

class Vehicle:
    def __init__(self, vid, route):
        self.id, self.route = vid, route
        self.i = 0
        self.pos = 0.0
        self.done = False

    @property
    def edge(self):
        return (self.route[self.i], self.route[self.i + 1])

class TrafficSim:
    def __init__(self, G, bus, n_vehicles=40, seed=0):
        random.seed(seed)
        self.G, self.bus, self.t = G, bus, 0
        self.hazards = {}
        nodes = list(G.nodes)
        self.vehicles = []
        for k in range(n_vehicles):
            s, d = random.sample(nodes, 2)
            route = nx.shortest_path(G, s, d, weight="weight")
            self.vehicles.append(Vehicle(k, route))

    def inject_hazard(self, edge, factor=0.1):
        self.hazards[edge] = factor

    def clear_hazard(self, edge):
        self.hazards.pop(edge, None)

    def reroute(self, vehicle):
        if vehicle.done or vehicle.i + 1 >= len(vehicle.route):
            return
        nxt, dest = vehicle.route[vehicle.i + 1], vehicle.route[-1]
        vehicle.route = vehicle.route[:vehicle.i + 1] + nx.shortest_path(
            self.G, nxt, dest, weight="weight")

    def step(self, dt=1.0):
        self.t += dt
        for v in self.vehicles:
            if v.done:
                continue
            e = v.edge
            ff = self.G.edges[e]["free_flow"]
            speed = ff * self.hazards.get(e, 1.0) * random.uniform(0.9, 1.0)
            v.pos += speed * dt
            if v.pos >= self.G.edges[e]["length"]:
                v.pos, v.i = 0.0, v.i + 1
                if v.i + 1 >= len(v.route):
                    v.done = True
            self.bus.publish(C.GPS, vehicle=v.id, edge=e, speed=speed, t=self.t)
