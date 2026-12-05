"""A graph neural network policy/value model over the Catan board (docs/imitation.md).

A drop-in alternative to PolicyValueNet: it takes the same raw v1 feature vector (1,002 numbers)
and returns the same outputs (370 actor-relative logits, value, optional points), so the trainer,
checkpoints, the "IL" player and the harness work unchanged. Checkpoints say which network they
hold in config["architecture"] ("mlp" or "gnn"); see model.build_model.

How it works:
1. The board graph is rebuilt from the feature vector. Its shape never changes: on Catanatron's
   BASE map, tile, port and node ids are the same on every board; only resources, numbers and
   port types are shuffled. Each of the 54 intersections gets a vector: buildings by player
   (relative to the mover, as in v1), production per resource from adjacent tiles, robber, port
   type, roads touching it by player, and how many land tiles it touches. Each of the 72 roads
   gets its owner.
2. The remaining features (hands, VPs, bank, dev cards, flags), normalized, go through an MLP to
   a global vector, which is added to every intersection's starting vector.
3. num_layers rounds of message passing: every intersection sums messages from its neighbors'
   vectors and from the roads touching it (who owns them), then updates itself through a
   residual MLP with layer norm. All weights are shared by all intersections.
4. Output heads. Settlement and city scores come from each node's vector; road scores from its
   two end nodes and its owner; robber scores (19 tiles x 5 victim choices) from the mean of the
   tile's 6 nodes. The other 95 actions, the value and the points come from the pooled board
   (mean and max over nodes) together with the global vector.
"""
from __future__ import annotations

import functools
import random
import re

import torch
from catanatron.models.enums import RESOURCES, ActionType
from catanatron.models.map import PORT_DIRECTION_TO_NODEREFS, build_map
from torch import nn

from catangrip.encoding.actions import ACTIONS, COLORS

NUM_NODES = 54
NUM_PLAYERS = 4
PORT_TYPES = (*RESOURCES, None)  # None = 3:1
_VICTIMS = (*COLORS, None)  # robber victim slots: COLORS[k] = k seats after the mover


@functools.lru_cache(1)
def board_topology():
    """The fixed BASE board: which nodes each tile and port touches, tile ids by coordinate."""
    # build_map shuffles resources and numbers with Python's global RNG, but the ids are always
    # the same. Restore the RNG so loading a model mid-game doesn't change the game.
    state = random.getstate()
    try:
        catan_map = build_map("BASE")
    finally:
        random.setstate(state)
    tiles = {tid: sorted(tile.nodes.values()) for tid, tile in catan_map.tiles_by_id.items()}
    # A port serves the 2 nodes on the edge it faces (as in Catanatron's map.port_nodes).
    ports = {pid: sorted(port.nodes[ref] for ref in PORT_DIRECTION_TO_NODEREFS[port.direction])
             for pid, port in catan_map.ports_by_id.items()}
    tile_ids = {coord: tile.id for coord, tile in catan_map.land_tiles.items()}
    return tiles, ports, tile_ids


def _per_node(matrix, h):
    """matrix (m, n) applied to every sample's node vectors h (B, n, d) -> (B, m, d).

    One plain matrix product over the whole batch; torch.matmul would instead broadcast the
    small fixed matrix into a batched product, which is several times slower on CPU.
    """
    b, n, d = h.shape
    out = matrix @ h.transpose(0, 1).reshape(n, b * d)
    return out.reshape(matrix.shape[0], b, d).transpose(0, 1)


def _column_index(columns):
    index = {name: i for i, name in enumerate(columns)}

    def get(name):
        if name not in index:
            raise ValueError(f"The graph model needs feature column {name}")
        return index[name]

    return get


class GraphPolicyValueNet(nn.Module):
    def __init__(self, mean, std, feature_columns, hidden_size=128, value_target="win",
                 auxiliary=False, num_layers=4):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1.")
        columns = list(feature_columns)
        col = _column_index(columns)
        tiles, ports, tile_of = board_topology()
        edges = sorted({tuple(map(int, m.groups())) for c in columns
                        if (m := re.match(r"F_EDGE\((\d+), (\d+)\)_P0_ROAD$", c))})
        if len(edges) != 72:
            raise ValueError(f"Expected 72 board edges in the feature columns, found {len(edges)}")
        self.value_target = value_target
        self.register_buffer("feature_mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("feature_std", torch.tensor(std, dtype=torch.float32))

        # Where each input comes from in the feature vector.
        board = re.compile(r"F_(NODE|EDGE|TILE|PORT)")
        self.register_buffer("global_index", torch.tensor(
            [i for i, c in enumerate(columns) if not board.match(c)]))
        self.register_buffer("building_index", torch.tensor(  # (54, 8)
            [[col(f"F_NODE{n}_P{p}_{b}") for p in range(NUM_PLAYERS) for b in ("SETTLEMENT", "CITY")]
             for n in range(NUM_NODES)]))
        self.register_buffer("road_index", torch.tensor(  # (72, 4)
            [[col(f"F_EDGE({a}, {b})_P{p}_ROAD") for p in range(NUM_PLAYERS)] for a, b in edges]))
        tile_ids = sorted(tiles)
        self.register_buffer("tile_resource_index", torch.tensor(  # (19, 5)
            [[col(f"F_TILE{t}_IS_{r}") for r in RESOURCES] for t in tile_ids]))
        self.register_buffer("tile_proba_index", torch.tensor([col(f"F_TILE{t}_PROBA") for t in tile_ids]))
        self.register_buffer("tile_robber_index", torch.tensor([col(f"F_TILE{t}_HAS_ROBBER") for t in tile_ids]))
        port_ids = sorted(ports)
        port_names = [r if r else "THREE_TO_ONE" for r in PORT_TYPES]
        self.register_buffer("port_type_index", torch.tensor(  # (9, 6)
            [[col(f"F_PORT{p}_IS_{name}") for name in port_names] for p in port_ids]))

        # Fixed incidence matrices.
        node_tile = torch.zeros(NUM_NODES, len(tile_ids))
        for j, t in enumerate(tile_ids):
            node_tile[tiles[t], j] = 1
        node_port = torch.zeros(NUM_NODES, len(port_ids))
        for j, p in enumerate(port_ids):
            node_port[ports[p], j] = 1
        node_edge = torch.zeros(NUM_NODES, len(edges))
        for j, (a, b) in enumerate(edges):
            node_edge[[a, b], j] = 1
        self.register_buffer("node_tile", node_tile)
        self.register_buffer("node_port", node_port)
        self.register_buffer("node_edge", node_edge)
        self.register_buffer("tile_node_mean", (node_tile / node_tile.sum(0)).T.contiguous())  # (19, 54)
        # Neighbors: a node has at most 3, so dividing by 3 keeps sums on the scale of one message.
        adjacency = torch.zeros(NUM_NODES, NUM_NODES)
        for a, b in edges:
            adjacency[a, b] = adjacency[b, a] = 1
        self.register_buffer("adjacency", adjacency / 3)

        # Where each head's outputs go among the 370 actions.
        node_position = {}
        order = []  # action indices in head order: settlements, cities, roads, robber, others
        for kind in (ActionType.BUILD_SETTLEMENT, ActionType.BUILD_CITY):
            node_position[kind] = {}
            for i, (k, value) in enumerate(ACTIONS):
                if k == kind:
                    node_position[kind][value] = i
            order += [node_position[kind][n] for n in range(NUM_NODES)]
        road_actions = {value: i for i, (k, value) in enumerate(ACTIONS) if k == ActionType.BUILD_ROAD}
        order += [road_actions[e] for e in edges]
        robber = {}
        for i, (k, value) in enumerate(ACTIONS):
            if k == ActionType.MOVE_ROBBER:
                coord, victim = value
                robber[(tile_of[coord], victim)] = i
        order += [robber[(t, v)] for t in tile_ids for v in _VICTIMS]
        others = sorted(set(range(len(ACTIONS))) - set(order))
        order += others
        if sorted(order) != list(range(len(ACTIONS))):
            raise AssertionError("graph heads don't cover the action space exactly once")
        self.num_other_actions = len(others)
        self.register_buffer("head_to_action", torch.argsort(torch.tensor(order)))

        # Layers.
        h = hidden_size
        node_in = 8 + 5 + 1 + 1 + len(PORT_TYPES) + NUM_PLAYERS + 1  # see _node_features
        num_global = len(self.global_index)
        self.global_encoder = nn.Sequential(nn.Linear(num_global, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.node_encoder = nn.Linear(node_in, h)
        # Each round, a node receives the sum of W_node h over its neighbors plus W_road (owner) over
        # the roads touching it. Dense products with the fixed 54 x 54 adjacency: on a graph this
        # small they are much faster than gathering and scattering per edge.
        self.message_nodes = nn.ModuleList(nn.Linear(h, h) for _ in range(num_layers))
        self.message_roads = nn.ModuleList(nn.Linear(NUM_PLAYERS, h, bias=False) for _ in range(num_layers))
        self.updates = nn.ModuleList(
            nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Linear(h, h)) for _ in range(num_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(h) for _ in range(num_layers))
        self.settlement = nn.Linear(h, 1)
        self.city = nn.Linear(h, 1)
        self.road = nn.Sequential(nn.Linear(h + NUM_PLAYERS, h), nn.ReLU(), nn.Linear(h, 1))
        self.robber = nn.Linear(h, len(_VICTIMS))
        self.trunk = nn.Sequential(nn.Linear(3 * h, h), nn.ReLU())
        self.policy = nn.Linear(h, self.num_other_actions)
        self.value = nn.Linear(h, 1)
        self.points = nn.Linear(h, 1) if auxiliary else None

    def _node_features(self, x):
        b = x.shape[0]
        buildings = x[:, self.building_index]  # (B, 54, 8)
        roads = x[:, self.road_index]  # (B, 72, 4)
        tile_resource = x[:, self.tile_resource_index]  # (B, 19, 5)
        proba = x[:, self.tile_proba_index]  # (B, 19)
        robber = x[:, self.tile_robber_index]  # (B, 19)
        production = torch.einsum("nt,btr->bnr", self.node_tile, tile_resource * proba[..., None])
        blocked = torch.einsum("nt,bt->bn", self.node_tile, robber * proba)[..., None]
        has_robber = torch.einsum("nt,bt->bn", self.node_tile, robber)[..., None]
        ports = torch.einsum("np,bpk->bnk", self.node_port, x[:, self.port_type_index])
        node_roads = torch.einsum("ne,bep->bnp", self.node_edge, roads)
        land_tiles = (self.node_tile.sum(1) / 3).expand(b, NUM_NODES)[..., None]
        # Scale production to about 0-1 (a node's best is 3 tiles of 5/36).
        nodes = torch.cat([buildings, production * 3, blocked * 3, has_robber, ports, node_roads / 3, land_tiles], -1)
        return nodes, roads, node_roads

    def forward(self, x):
        nodes, roads, node_roads = self._node_features(x)
        g = self.global_encoder(((x - self.feature_mean) / self.feature_std)[:, self.global_index])
        h = self.node_encoder(nodes) + g[:, None, :]
        layers = zip(self.message_nodes, self.message_roads, self.updates, self.norms)
        for message_node, message_road, update, norm in layers:
            from_neighbors = _per_node(self.adjacency, message_node(h))  # (B, 54, h)
            # Linear, so applying it to each node's road counts equals summing it over its roads.
            from_roads = message_road(node_roads) / 3  # (B, 54, h)
            incoming = torch.relu(from_neighbors + from_roads)
            h = norm(h + update(torch.cat([h, incoming], -1)))
        pooled = self.trunk(torch.cat([h.mean(1), h.amax(1), g], -1))
        ends = _per_node(self.node_edge.T, h)  # (B, 72, h): sum of each road's two end nodes
        tiles = _per_node(self.tile_node_mean, h)  # (B, 19, h)
        heads = torch.cat([
            self.settlement(h).squeeze(-1),  # (B, 54)
            self.city(h).squeeze(-1),  # (B, 54)
            self.road(torch.cat([ends, roads], -1)).squeeze(-1),  # (B, 72)
            self.robber(tiles).flatten(1),  # (B, 19 * 5)
            self.policy(pooled),  # (B, 95)
        ], -1)
        raw_value = self.value(pooled).squeeze(-1)
        return {
            "logits": heads.index_select(1, self.head_to_action),
            "value": raw_value if self.value_target == "win" else raw_value.tanh(),
            "points": self.points(pooled).squeeze(-1) if self.points is not None else None,
        }

    def win_probability(self, value):
        return value.sigmoid() if self.value_target == "win" else (value + 1) / 2
