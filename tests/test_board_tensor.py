"""Tests for catangrip/encoding/board.py. Run with: pytest tests/test_board_tensor.py"""

import random

import numpy as np
import pytest
import torch
from catanatron import Color, Game
from catanatron.features import create_sample
from catanatron.gym.board_tensor_features import NUMERIC_FEATURES, create_board_tensor
from catanatron.models.enums import CITY, RESOURCES
from catanatron.models.map import BASE_MAP_TEMPLATE, PORT_DIRECTION_TO_NODEREFS, CatanMap
from catanatron.gym.board_tensor_features import get_node_and_edge_maps
from catanatron.players import REGISTRY
from catanatron.state_functions import get_player_buildings

from catangrip.encoding import board, v1

COLORS = list(Color)[:4]


def positions(seed, every=5, max_ticks=2000):
    """(game, v1 rows for all 4 views, Catanatron's tensors for them) every few moves of one game."""
    players = [REGISTRY.build(code, color) for code, color in zip(("F", "W", "R", "W"), COLORS)]
    game = Game(players, seed=seed)
    for tick in range(max_ticks):
        if game.winning_color() is not None:
            break
        if tick % every == 0:
            rows = np.stack([v1.features(game, c) for c in COLORS])
            expected = np.stack([create_board_tensor(game, c, channels_first=True) for c in COLORS])
            yield game, rows, expected
        game.play_tick()


@pytest.fixture(scope="module")
def sampled():
    """About 160 positions x 4 views from 3 games, with what they cover."""
    rows, expected, cities, robber_moved = [], [], 0, False
    for seed in range(3):
        for game, x, bt in positions(seed):
            rows.append(x)
            expected.append(bt)
            cities += sum(len(get_player_buildings(game.state, c, CITY)) for c in COLORS)
            desert = next(c for c, t in game.state.board.map.land_tiles.items() if t.resource is None)
            robber_moved |= game.state.board.robber_coordinate != desert
    return np.concatenate(rows), np.concatenate(expected), cities, robber_moved


def test_matches_catanatrons_board_tensor(sampled):
    rows, expected, cities, robber_moved = sampled
    assert cities > 0 and robber_moved  # the positions cover cities and a moved robber
    assert expected.shape[1:] == board.SHAPE
    np.testing.assert_allclose(board.tensor(rows), expected, rtol=0, atol=1e-12)


def test_one_row_and_numeric_features():
    game, x, expected = next(positions(seed=7, every=40))
    assert board.tensor(x[0]).shape == board.SHAPE
    np.testing.assert_allclose(board.tensor(x[0]), expected[0], rtol=0, atol=1e-12)
    # numeric() is the gym env's "numeric" half of the observation
    assert board.NUMERIC_NAMES == tuple(NUMERIC_FEATURES) and len(board.NUMERIC_NAMES) == 76
    sample = create_sample(game, COLORS[0])
    np.testing.assert_array_equal(board.numeric(x[0]), [float(sample[f]) for f in NUMERIC_FEATURES])
    assert board.numeric(x).shape == (4, 76)


def test_resource_planes_are_each_nodes_production():
    """At a node's cell, the 5 resource planes are the node's production, as F's formula sums it."""
    game = Game([REGISTRY.build("R", c) for c in COLORS], seed=11)
    planes = board.tensor(v1.features(game, COLORS[0]))
    production = game.state.board.map.node_production
    for node, (w, h) in enumerate(board.NODE_CELLS):
        for r, resource in enumerate(RESOURCES):
            assert planes[8 + r, w, h] == pytest.approx(production[node].get(resource, 0.0), abs=1e-12)


def test_node_production_is_the_resource_planes_at_node_cells(sampled):
    rows = sampled[0][:100]
    planes, production = board.tensor(rows), board.node_production(rows)
    assert production.shape == (100, board.NUM_NODES, 5)
    for node, (w, h) in enumerate(board.NODE_CELLS):
        np.testing.assert_allclose(production[:, node], planes[:, 8:13, w, h], rtol=0, atol=1e-12)
    assert board.node_production(rows[0]).shape == (board.NUM_NODES, 5)


def test_geometry_is_the_same_on_every_base_map():
    node_map, _ = get_node_and_edge_maps()
    for seed in range(20):
        catan_map = CatanMap.from_template(BASE_MAP_TEMPLATE, rng=random.Random(seed))
        for tile in catan_map.land_tiles.values():
            assert {node_map[n] for n in tile.nodes.values()} == set(board.TILE_CELLS[tile.id])
        for port_id, port in catan_map.ports_by_id.items():
            a, b = PORT_DIRECTION_TO_NODEREFS[port.direction]
            assert {node_map[port.nodes[a]], node_map[port.nodes[b]]} == set(board.PORT_CELLS[port_id])


def test_torch_matches_numpy_and_keeps_dtype_and_device(sampled):
    rows = sampled[0][:256]
    reference = board.tensor(rows)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for device in devices:
        x = torch.as_tensor(rows, dtype=torch.float32, device=device)
        planes = board.tensor(x)
        assert planes.shape == (256, *board.SHAPE) and planes.dtype == torch.float32
        assert planes.device.type == device
        np.testing.assert_allclose(planes.cpu().numpy(), reference, rtol=0, atol=1e-6)
        assert board.numeric(x).device.type == device


def test_rejects_wrong_inputs():
    with pytest.raises(ValueError):
        board.tensor(np.zeros(1001))
    with pytest.raises(TypeError):  # e.g. load_dataset.py's uint8 rows, whose probabilities are pips
        board.tensor(np.zeros((2, v1.NUM_FEATURES), dtype=np.uint8))
