"""Catanatron's board tensor, rebuilt from v1 features: v1 rows -> 20 x 21 x 11 planes for a CNN.

Usage:
    from catangrip.encoding import board, v1

    x = v1.features(game, color)    # (1002,), or a batch (N, 1002) of the dataset's F_* columns
    planes = board.tensor(x)        # (20, 21, 11), or (N, 20, 21, 11)
    numbers = board.numeric(x)      # (76,), or (N, 76): everything in v1 that isn't on the board
    spots = board.node_production(x)  # (54, 5), or (N, 54, 5): each node's production per resource

All three take numpy arrays or torch tensors and return the same kind, with the same dtype and
device. That lets the conversion run on the GPU inside a training loop. Together they are
Catanatron's "mixed" observation: the gym env's {"board", "numeric"} from
catanatron/gym/board_tensor_features.py. They are computed from v1, which every dataset
already has, so no dataset needs regenerating. tests/test_board_tensor.py checks that
tensor(v1.features(game, color)) equals Catanatron's create_board_tensor(game, color,
channels_first=True), up to float rounding.

THE GRID
    Catanatron lays the hex board out as a brick wall, 21 cells wide and 11 high. Nodes sit on
    cells whose coordinates (w, h) are both even, and roads sit on the cells between them. 154
    of the 231 cells are a node or an edge; the rest are always 0. NODE_CELLS, EDGE_CELLS and
    TILE_CELLS give the cells of each node, edge and tile. Use them to read a CNN's output at
    a particular spot, e.g. a policy head that scores "settle here" at each node's cell
    (catangrip/imitation/cnn.py does). TILE_COORDINATES gives each tile id's cube
    coordinate, as robber actions name tiles; NODE_TILES says which tiles each node touches.

THE 20 CHANNELS (CHANNEL_NAMES), from the encoded player's view: P0 is that player and
P1..P3 follow in turn order, the same as v1
    0-7    P0..P3 buildings (1 = settlement, 2 = city) and roads, alternating, P0 first
    8-12   WOOD, BRICK, SHEEP, WHEAT, ORE: on each node, the summed probability that an
           adjacent tile's number is rolled. That is the node's production per resource, the
           number ValueFunctionPlayer's formula adds up over its buildings. v1 itself only
           has per-tile probabilities.
    13     robber: 1 on the 6 nodes of the robbed tile
    14-19  ports: 1 on the 2 nodes of each WOOD, BRICK, SHEEP, WHEAT, ORE and 3:1 port

UNITS
    The input must be in v1 units, as v1.features() and the raw dataset's F_* columns give
    them. scripts/data/inspect_dataset.py's processed files store tile probabilities as pips (x 36)
    in uint8. Convert those to float and divide the TILE*_PROBA columns by 36 first; integer
    input is refused so this can't be missed.
"""

import random
import re

import numpy as np
from catanatron.gym.board_tensor_features import (
    HEIGHT,
    WIDTH,
    get_node_and_edge_maps,
    get_tile_coordinate_map,
    is_graph_feature,
)
from catanatron.models.enums import RESOURCES
from catanatron.models.map import BASE_MAP_TEMPLATE, PORT_DIRECTION_TO_NODEREFS, CatanMap

from catangrip.encoding import v1

NUM_PLAYERS = v1.NUM_PLAYERS
CHANNEL_NAMES = (
    *(f"P{i}_{kind}" for i in range(NUM_PLAYERS) for kind in ("BUILDINGS", "ROADS")),
    *RESOURCES,
    "ROBBER",
    *(f"PORT_{resource}" for resource in RESOURCES),
    "PORT_THREE_TO_ONE",
)
SHAPE = (len(CHANNEL_NAMES), WIDTH, HEIGHT)  # (20, 21, 11), like create_board_tensor(channels_first=True)

NUMERIC_NAMES = tuple(name for name in v1.FEATURE_NAMES if not is_graph_feature(name))
NUMERIC_INDEX = np.array([v1.FEATURE_NAMES.index(name) for name in NUMERIC_NAMES])  # 76 positions

_INDEX = {name: i for i, name in enumerate(v1.FEATURE_NAMES)}
_EDGE_NAME = re.compile(r"EDGE\((\d+), (\d+)\)_P0_ROAD")
EDGES = tuple(  # the 72 roads, (a, b) with a < b, in v1 order
    (int(m[1]), int(m[2])) for m in map(_EDGE_NAME.fullmatch, v1.FEATURE_NAMES) if m
)
NUM_NODES = sum(1 for name in v1.FEATURE_NAMES if re.fullmatch(r"NODE\d+_P0_SETTLEMENT", name))
NUM_TILES = sum(1 for name in v1.FEATURE_NAMES if re.fullmatch(r"TILE\d+_PROBA", name))
NUM_PORTS = sum(1 for name in v1.FEATURE_NAMES if re.fullmatch(r"PORT\d+_IS_THREE_TO_ONE", name))
_PORT_KINDS = (*RESOURCES, "THREE_TO_ONE")


def _geometry():
    """Cells of every node, edge, tile and port, laid out exactly as create_board_tensor does.

    Positions are the same on every BASE map; only resources, numbers and port types are
    shuffled (tests check this). A private rng leaves the global random module untouched.
    """
    catan_map = CatanMap.from_template(BASE_MAP_TEMPLATE, rng=random.Random(0))
    node_map, edge_map = get_node_and_edge_maps()
    tile_map = get_tile_coordinate_map()
    nodes = tuple(node_map[n] for n in range(NUM_NODES))
    edges = tuple(edge_map[e] for e in EDGES)
    tiles, coordinates = [None] * NUM_TILES, [None] * NUM_TILES
    for coordinate, tile in catan_map.land_tiles.items():
        h, w = tile_map[coordinate]  # top-left corner; the tile's 6 nodes are 2 cells apart
        tiles[tile.id] = tuple((w + dw, h + dh) for dh in (0, 2) for dw in (0, 2, 4))
        coordinates[tile.id] = coordinate
    ports = [None] * NUM_PORTS
    for port_id, port in catan_map.ports_by_id.items():
        a, b = PORT_DIRECTION_TO_NODEREFS[port.direction]
        ports[port_id] = (node_map[port.nodes[a]], node_map[port.nodes[b]])
    return nodes, edges, tuple(tiles), tuple(ports), tuple(coordinates)


# (w, h) cells by node id, by edge (EDGES order), by tile id, by port id; tiles' cube coordinates
NODE_CELLS, EDGE_CELLS, TILE_CELLS, PORT_CELLS, TILE_COORDINATES = _geometry()
# NODE_TILES[n, t] = 1 when node n is a corner of tile t
NODE_TILES = np.array([[float(cell in TILE_CELLS[t]) for t in range(NUM_TILES)] for cell in NODE_CELLS])


def _placement(cells_per_item):
    """(items, 231) matrix with a 1 at each item's cells; cell (w, h) is column w * HEIGHT + h."""
    matrix = np.zeros((len(cells_per_item), WIDTH * HEIGHT))
    for i, cells in enumerate(cells_per_item):
        for w, h in cells:
            matrix[i, w * HEIGHT + h] = 1.0
    return matrix


_ARRAYS = {
    # feature positions in a v1 row
    "settlement": np.array(
        [[_INDEX[f"NODE{n}_P{i}_SETTLEMENT"] for n in range(NUM_NODES)] for i in range(NUM_PLAYERS)]
    ),
    "city": np.array(
        [[_INDEX[f"NODE{n}_P{i}_CITY"] for n in range(NUM_NODES)] for i in range(NUM_PLAYERS)]
    ),
    "road": np.array([[_INDEX[f"EDGE{e}_P{i}_ROAD"] for e in EDGES] for i in range(NUM_PLAYERS)]),
    "tile_resource": np.array(
        [[_INDEX[f"TILE{t}_IS_{r}"] for r in RESOURCES] for t in range(NUM_TILES)]
    ),
    "tile_proba": np.array([_INDEX[f"TILE{t}_PROBA"] for t in range(NUM_TILES)]),
    "robber": np.array([_INDEX[f"TILE{t}_HAS_ROBBER"] for t in range(NUM_TILES)]),
    "port": np.array([[_INDEX[f"PORT{p}_IS_{k}"] for k in _PORT_KINDS] for p in range(NUM_PORTS)]),
    "numeric": NUMERIC_INDEX,
    "node_tiles": NODE_TILES,
    # where each node, edge, tile and port goes on the grid
    "node_place": _placement([[cell] for cell in NODE_CELLS]),
    "edge_place": _placement([[cell] for cell in EDGE_CELLS]),
    "tile_place": _placement(TILE_CELLS),
    "port_place": _placement(PORT_CELLS),
}
_CACHE = {}  # the arrays above as the caller's kind, dtype and device


def _backend(x):
    """(array module, constants) for x: numpy or torch, matching x's dtype and device."""
    if type(x).__module__.startswith("torch"):
        import torch

        if not x.is_floating_point():
            raise TypeError(f"expected float v1 features, got {x.dtype} (see UNITS in board.py)")
        key = ("torch", x.dtype, x.device)
        if key not in _CACHE:
            _CACHE[key] = {
                name: torch.as_tensor(a, dtype=x.dtype if a.dtype.kind == "f" else torch.long,
                                      device=x.device)
                for name, a in _ARRAYS.items()
            }
        return torch, _CACHE[key]
    if not np.issubdtype(x.dtype, np.floating):
        raise TypeError(f"expected float v1 features, got {x.dtype} (see UNITS in board.py)")
    key = ("numpy", x.dtype)
    if key not in _CACHE:
        _CACHE[key] = {
            name: a.astype(x.dtype) if a.dtype.kind == "f" else a for name, a in _ARRAYS.items()
        }
    return np, _CACHE[key]


def _rows(x):
    x = x if type(x).__module__.startswith("torch") else np.asarray(x)
    if x.ndim not in (1, 2) or x.shape[-1] != v1.NUM_FEATURES:
        raise ValueError(f"expected v1 rows of {v1.NUM_FEATURES} features, got shape {tuple(x.shape)}")
    return x


def tensor(x):
    """v1 features (1002,) or (N, 1002) -> board planes (20, 21, 11) or (N, 20, 21, 11)."""
    x = _rows(x)
    xp, c = _backend(x)
    rows = x.reshape(-1, v1.NUM_FEATURES)
    n = rows.shape[0]
    buildings = rows[:, c["settlement"]] + 2 * rows[:, c["city"]]  # (N, 4 players, 54 nodes)
    roads = rows[:, c["road"]]  # (N, 4, 72 edges)
    players = xp.stack([buildings @ c["node_place"], roads @ c["edge_place"]], 2)  # (N, 4, 2, 231)
    production = rows[:, c["tile_resource"]] * rows[:, c["tile_proba"]][:, :, None]  # (N, 19, 5)
    planes = xp.concatenate(
        [
            players.reshape(n, 2 * NUM_PLAYERS, -1),
            xp.einsum("ntr,tc->nrc", production, c["tile_place"]),  # each tile's odds on its nodes
            (rows[:, c["robber"]] @ c["tile_place"])[:, None],
            xp.einsum("npk,pc->nkc", rows[:, c["port"]], c["port_place"]),
        ],
        1,
    )
    return planes.reshape(SHAPE if x.ndim == 1 else (n, *SHAPE))


def numeric(x):
    """v1 features (1002,) or (N, 1002) -> the 76 that aren't on the board, in NUMERIC_NAMES order."""
    x = _rows(x)
    _, c = _backend(x)
    return x[..., c["numeric"]]


def node_production(x):
    """v1 features (1002,) or (N, 1002) -> (54, 5) or (N, 54, 5): each node's production per resource.

    The same numbers as tensor(x)'s resource planes read at NODE_CELLS, without the grid: the
    summed probability that a tile touching the node, of that resource, has its number rolled.
    """
    x = _rows(x)
    xp, c = _backend(x)
    rows = x.reshape(-1, v1.NUM_FEATURES)
    per_tile = rows[:, c["tile_resource"]] * rows[:, c["tile_proba"]][:, :, None]  # (N, 19, 5)
    production = xp.einsum("kt,ntr->nkr", c["node_tiles"], per_tile)
    return production[0] if x.ndim == 1 else production
