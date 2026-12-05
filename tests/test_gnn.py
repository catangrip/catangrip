"""Tests for catangrip/imitation/gnn.py (the GNN policy/value network).

Run from the repo root:
    pytest tests/test_gnn.py

Checks that the board graph rebuilt from v1 features matches the live game, that each output
head lands on the right actions, and that a GNN trains, resumes, loads and plays through the
same trainer, checkpoint and "IL" player as the MLP. Generates 4 games of F bots (~3 s).
"""

import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from catanatron import Color, Game, RandomPlayer
from catanatron.models.enums import RESOURCES, ActionType
from catanatron.models.map import build_map, number_probability

from catangrip.encoding import v1
from catangrip.encoding.actions import ACTIONS, COLORS
from catangrip.evaluation.harness import evaluate
from catangrip.imitation.model import load_checkpoint
from catangrip.imitation.train import main
from catangrip.imitation.gnn import NUM_NODES, GraphPolicyValueNet, board_topology

REPO_ROOT = Path(__file__).resolve().parent.parent
N = len(v1.COLUMNS)


def small_model(**kwargs):
    return GraphPolicyValueNet([0.0] * N, [1.0] * N, v1.COLUMNS, hidden_size=16, num_layers=2, **kwargs)


def midgame(seed=3, ticks=300):
    random.seed(seed)
    np.random.seed(seed)
    players = [RandomPlayer(c) for c in (Color.RED, Color.BLUE, Color.WHITE, Color.ORANGE)]
    game = Game(players, seed=seed, catan_map=build_map("BASE"))
    for _ in range(ticks):
        if game.winning_color() is not None:
            break
        game.play_tick()
    return game


def test_topology_is_the_same_on_every_board_and_loading_keeps_the_rng():
    board_topology.cache_clear()
    random.seed(5)
    expected = random.random()
    random.seed(5)
    tiles, ports, tile_ids = board_topology()
    assert random.random() == expected, "building the topology must not consume the global RNG"
    for seed in range(5):
        random.seed(seed)
        m = build_map("BASE")
        assert {t: sorted(tile.nodes.values()) for t, tile in m.tiles_by_id.items()} == tiles
        assert {c: t.id for c, t in m.land_tiles.items()} == tile_ids
    assert len(tiles) == 19 and len(ports) == 9 and all(len(p) == 2 for p in ports.values())


def test_node_features_match_the_live_game():
    game = midgame()
    color = game.state.current_color()
    model = small_model()
    x = torch.as_tensor(v1.features(game, color), dtype=torch.float32)[None]
    nodes, roads, _ = model._node_features(x)
    nodes = nodes[0]
    catan_map = game.state.board.map
    seating = list(game.state.colors)
    me = seating.index(color)
    buildings = {}
    for node, (owner, kind) in game.state.board.buildings.items():
        buildings[node] = ((seating.index(owner) - me) % 4, kind)
    assert buildings, "the test game should have buildings by now"
    for n in range(NUM_NODES):
        flags = nodes[n, :8].reshape(4, 2)  # player (relative) x (settlement, city)
        if n in buildings:
            p, kind = buildings[n]
            assert flags[p, 0 if kind == "SETTLEMENT" else 1] == 1
            assert flags.sum() == 1
        else:
            assert flags.sum() == 0
        production = {r: 0.0 for r in RESOURCES}
        for tile in catan_map.adjacent_tiles[n]:
            if tile.resource is not None:
                production[tile.resource] += number_probability(tile.number)
        np.testing.assert_allclose(nodes[n, 8:13].numpy() / 3, [production[r] for r in RESOURCES], atol=1e-6)
        port = nodes[n, 15:21].numpy()  # one-hot: 5 resources, then 3:1
        served = [r for r, ns in catan_map.port_nodes.items() if n in ns]
        expected_port = np.zeros(6)
        for r in served:
            expected_port[5 if r is None else RESOURCES.index(r)] = 1
        np.testing.assert_array_equal(port, expected_port)
    owned_roads = int(roads.sum())
    assert owned_roads == len(game.state.board.roads) // 2  # Catanatron stores both directions


def test_each_head_lands_on_its_own_actions():
    model = small_model()
    tiles, _, tile_of = board_topology()
    tile_order = sorted(tiles)
    edges = sorted(v for k, v in ACTIONS if k == ActionType.BUILD_ROAD)
    victims = (*COLORS, None)
    # Feed head outputs numbered 0..369 in head order and see where each lands.
    position = torch.arange(len(ACTIONS)).index_select(0, model.head_to_action).tolist()
    for i, (kind, value) in enumerate(ACTIONS):
        if kind == ActionType.BUILD_SETTLEMENT:
            assert position[i] == value
        elif kind == ActionType.BUILD_CITY:
            assert position[i] == 54 + value
        elif kind == ActionType.BUILD_ROAD:
            assert position[i] == 108 + edges.index(value)
        elif kind == ActionType.MOVE_ROBBER:
            coord, victim = value
            assert position[i] == 180 + 5 * tile_order.index(tile_of[coord]) + victims.index(victim)
        else:
            assert position[i] >= 275
    assert sorted(position) == list(range(len(ACTIONS)))


def test_outputs_have_the_mlp_shapes_and_gradients_reach_every_head():
    model = small_model(auxiliary=True)
    game = midgame()
    x = torch.as_tensor(np.stack([v1.features(game, c) for c in game.state.colors]), dtype=torch.float32)
    out = model(x)
    assert out["logits"].shape == (4, len(ACTIONS)) and out["value"].shape == (4,) and out["points"].shape == (4,)
    (out["logits"].sum() + out["value"].sum() + out["points"].sum()).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


@pytest.fixture(scope="module")
def f_games(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data")
    config = folder / "tiny.toml"
    config.write_text(f'''
name = "tiny"
output_dir = "{folder.as_posix()}"
seed = 1
include_board_tensor = false
save_json = true
split = {{ train = 0.5, val = 0.5, test = 0.0 }}
[game]
map_type = "BASE"
vps_to_win = 10
discard_limit = 7
[[matchups]]
name = "expert_F4"
players = ["F", "F", "F", "F"]
games = 4
use_for = ["policy", "value"]
''')
    subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "data" / "generate_dataset.py"), str(config), "--workers", "2"],
                   check=True, capture_output=True)
    return folder / "tiny"


def test_gnn_trains_resumes_loads_and_plays(f_games, tmp_path):
    out = tmp_path / "gnn"
    common = ["--device", "cpu", "--batch-size", "64", "--skip-test", "--policy-strategy", "action_balanced"]
    main([str(f_games), "--out", str(out), "--architecture", "gnn", "--hidden-size", "16",
          "--num-layers", "2", "--epochs", "1", *common])
    model, saved = load_checkpoint(out / "last.pt")
    assert isinstance(model, GraphPolicyValueNet) and saved["config"]["architecture"] == "gnn"
    main([str(f_games), "--resume", str(out / "last.pt"), "--epochs", "2", *common])
    _, resumed = load_checkpoint(out / "last.pt")
    assert resumed["epoch"] == 2
    with pytest.raises(ValueError, match="Cannot change --architecture"):
        main([str(f_games), "--resume", str(out / "last.pt"), "--epochs", "3", "--architecture", "mlp", *common])

    spec = "IL:" + os.path.relpath(out / "best.pt").replace("\\", "/")  # see spec_path in test_players.py
    games, summary = evaluate(spec, "R", num_games=2, seed=0, workers=1)
    assert summary["games"] == 2
