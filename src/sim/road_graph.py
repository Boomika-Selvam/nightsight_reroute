import networkx as nx
from src.common.config import FREE_FLOW_SPEED

def build_grid(n=6, seg_len=500.0):
    """n x n city grid, directed edges both ways."""
    U = nx.grid_2d_graph(n, n)
    G = nx.DiGraph()
    for u, v in U.edges():
        for a, b in ((u, v), (v, u)):
            G.add_edge(a, b,
                       length=seg_len,
                       free_flow=FREE_FLOW_SPEED,
                       base_time=seg_len / FREE_FLOW_SPEED,
                       weight=seg_len / FREE_FLOW_SPEED)
    return G
