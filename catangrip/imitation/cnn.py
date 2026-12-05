"""Two more imitation networks, to separate what helps (docs/imitation.md).

- "mlp_production": Deepro's MLP, also given each node's production per resource (54 x 5 = 270
  numbers, from catangrip/encoding/board.py) next to the 1,002 v1 features. It has the same
  information about the board as the CNN and the GNN, but no spatial structure: every spot's
  inputs and outputs still have their own weights. It tests whether the missing piece was the
  information.
- "cnn": a residual CNN over Catanatron's board tensor (catangrip/encoding/board.py). The input
  is the 20 board planes on the 21 x 11 grid, plus 2 fixed planes marking node and road cells,
  so the network knows which cells are which. It has location heads like the GNN's: "settle
  here" and "build a city here" are read at each node's cell, "road here" at the road's cell,
  and the robber from the mean of the tile's 6 corners. The other 95 actions and the value come
  from the pooled board together with the non-board features.

Both are drop-in alternatives to PolicyValueNet, like gnn.GraphPolicyValueNet. They take
the same raw v1 input and return the same outputs (370 actor-relative logits, value, optional
points), so the trainer, checkpoints, the "IL" player and the harness work unchanged.
Checkpoints say which network they hold in config["architecture"]; see model.build_model.
"""
from __future__ import annotations

import torch
from catanatron.models.enums import RESOURCES, ActionType
from torch import nn

from catangrip.encoding import board, v1
from catangrip.encoding.actions import ACTIONS, COLORS

PRODUCTION_SCALE = 3.0  # a node's best production is 3 tiles x 5/36: scaled to about 0-1.25
VICTIMS = (*COLORS, None)  # robber victim slots: COLORS[k] = k seats after the mover


def _check_columns(feature_columns):
    if tuple(feature_columns) != v1.COLUMNS:
        raise ValueError("These networks need the v1 feature columns, in v1 order (v1.COLUMNS).")


def location_order():
    """Action indices in head order: 54 settlements, 54 cities, 72 roads, 19 x 5 robber, the rest.

    Returns (order, number of other actions). Robber actions are tile-major, VICTIMS inside.
    """
    index = {action: i for i, action in enumerate(ACTIONS)}
    order = [index[(ActionType.BUILD_SETTLEMENT, n)] for n in range(board.NUM_NODES)]
    order += [index[(ActionType.BUILD_CITY, n)] for n in range(board.NUM_NODES)]
    order += [index[(ActionType.BUILD_ROAD, e)] for e in board.EDGES]
    order += [index[(ActionType.MOVE_ROBBER, (c, v))] for c in board.TILE_COORDINATES for v in VICTIMS]
    taken = set(order)
    others = [i for i in range(len(ACTIONS)) if i not in taken]
    order += others
    if sorted(order) != list(range(len(ACTIONS))):
        raise AssertionError("location heads don't cover the action space exactly once")
    return order, len(others)


class ProductionMLP(nn.Module):
    """PolicyValueNet with each node's production per resource as 270 extra inputs."""

    def __init__(self, mean, std, feature_columns, hidden_size=256, value_target="win",
                 auxiliary=False, num_layers=2):
        super().__init__()
        _check_columns(feature_columns)
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1.")
        self.register_buffer("feature_mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("feature_std", torch.tensor(std, dtype=torch.float32))
        self.value_target = value_target
        layers, width = [], len(mean) + board.NUM_NODES * len(RESOURCES)
        for _ in range(num_layers):
            layers += [nn.Linear(width, hidden_size), nn.ReLU()]
            width = hidden_size
        self.encoder = nn.Sequential(*layers)
        self.policy = nn.Linear(hidden_size, len(ACTIONS))
        self.value = nn.Linear(hidden_size, 1)
        self.points = nn.Linear(hidden_size, 1) if auxiliary else None

    def forward(self, x):
        production = board.node_production(x).flatten(1) * PRODUCTION_SCALE  # (B, 270)
        encoded = self.encoder(torch.cat([(x - self.feature_mean) / self.feature_std, production], 1))
        raw_value = self.value(encoded).squeeze(-1)
        return {
            "logits": self.policy(encoded),
            "value": raw_value if self.value_target == "win" else raw_value.tanh(),
            "points": self.points(encoded).squeeze(-1) if self.points is not None else None,
        }

    def win_probability(self, value):
        return value.sigmoid() if self.value_target == "win" else (value + 1) / 2


class _Residual(nn.Module):
    """Two 3 x 3 convolutions with a skip connection, normalized per sample (GroupNorm with one
    group), so training and single-position inference behave the same."""

    def __init__(self, width):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(1, width), nn.Conv2d(width, width, 3, padding=1)
        self.norm2, self.conv2 = nn.GroupNorm(1, width), nn.Conv2d(width, width, 3, padding=1)

    def forward(self, f):
        y = self.conv1(torch.relu(self.norm1(f)))
        return f + self.conv2(torch.relu(self.norm2(y)))


def _flat(cells):
    return [w * board.HEIGHT + h for w, h in cells]


class BoardCNNPolicyValueNet(nn.Module):
    """Residual CNN over the board tensor with location heads; num_layers residual blocks."""

    def __init__(self, mean, std, feature_columns, hidden_size=64, value_target="win",
                 auxiliary=False, num_layers=4):
        super().__init__()
        _check_columns(feature_columns)
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1.")
        self.register_buffer("feature_mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("feature_std", torch.tensor(std, dtype=torch.float32))
        self.value_target = value_target
        self.register_buffer("numeric_index", torch.as_tensor(board.NUMERIC_INDEX))
        scale = torch.ones(board.SHAPE[0])
        scale[2 * board.NUM_PLAYERS: 2 * board.NUM_PLAYERS + len(RESOURCES)] = PRODUCTION_SCALE
        self.register_buffer("plane_scale", scale[:, None, None])
        cells = torch.zeros(2, board.WIDTH * board.HEIGHT)
        self.register_buffer("node_cells", torch.tensor(_flat(board.NODE_CELLS)))  # (54,)
        self.register_buffer("edge_cells", torch.tensor(_flat(board.EDGE_CELLS)))  # (72,)
        self.register_buffer("tile_cells", torch.tensor([_flat(t) for t in board.TILE_CELLS]))  # (19, 6)
        cells[0, self.node_cells] = 1
        cells[1, self.edge_cells] = 1
        self.register_buffer("cell_planes", cells.reshape(1, 2, board.WIDTH, board.HEIGHT))

        h = hidden_size
        self.global_encoder = nn.Sequential(
            nn.Linear(len(board.NUMERIC_NAMES), h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.stem = nn.Conv2d(board.SHAPE[0] + 2, h, 3, padding=1)
        self.blocks = nn.Sequential(*(_Residual(h) for _ in range(num_layers)))
        self.final_norm = nn.GroupNorm(1, h)
        self.spots = nn.Sequential(nn.Conv2d(h, h, 1), nn.ReLU(), nn.Conv2d(h, 3, 1))  # settle, city, road
        self.robber = nn.Linear(h, len(VICTIMS))
        self.trunk = nn.Sequential(nn.Linear(3 * h, h), nn.ReLU())
        order, num_others = location_order()
        self.register_buffer("head_to_action", torch.argsort(torch.tensor(order)))
        self.policy = nn.Linear(h, num_others)  # the actions not tied to one spot
        self.value = nn.Linear(h, 1)
        self.points = nn.Linear(h, 1) if auxiliary else None

    def forward(self, x):
        b = x.shape[0]
        planes = board.tensor(x) * self.plane_scale  # (B, 20, 21, 11)
        planes = torch.cat([planes, self.cell_planes.expand(b, -1, -1, -1)], 1)
        g = self.global_encoder(((x - self.feature_mean) / self.feature_std)[:, self.numeric_index])
        f = self.stem(planes) + g[:, :, None, None]  # the non-board features reach every cell
        f = torch.relu(self.final_norm(self.blocks(f)))  # (B, h, 21, 11)
        cells = f.flatten(2)  # (B, h, 231)
        spots = self.spots(f).flatten(2)  # (B, 3, 231)
        nodes = cells[:, :, self.node_cells]  # (B, h, 54)
        tiles = cells[:, :, self.tile_cells].mean(-1).transpose(1, 2)  # (B, 19, h)
        pooled = self.trunk(torch.cat([nodes.mean(-1), nodes.amax(-1), g], -1))
        heads = torch.cat([  # in location_order()
            spots[:, 0, self.node_cells],  # settlements (B, 54)
            spots[:, 1, self.node_cells],  # cities (B, 54)
            spots[:, 2, self.edge_cells],  # roads (B, 72)
            self.robber(tiles).flatten(1),  # robber (B, 19 * 5)
            self.policy(pooled),  # the other 95
        ], -1)
        raw_value = self.value(pooled).squeeze(-1)
        return {
            "logits": heads.index_select(1, self.head_to_action),
            "value": raw_value if self.value_target == "win" else raw_value.tanh(),
            "points": self.points(pooled).squeeze(-1) if self.points is not None else None,
        }

    def win_probability(self, value):
        return value.sigmoid() if self.value_target == "win" else (value + 1) / 2
