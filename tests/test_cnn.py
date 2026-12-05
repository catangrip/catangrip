"""Tests for catangrip/imitation/cnn.py (the CNN and the production MLP).

Run from the repo root:
    pytest tests/test_cnn.py

Checks that each CNN head lands on the right actions, that both networks have the MLP's output
shapes with gradients reaching every layer, and that both train, resume, load and play through
the same trainer, checkpoint and "IL" player as the MLP. Generates 4 games of F bots (~3 s).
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
from catanatron.models.enums import ActionType

from catangrip.encoding import board, v1
from catangrip.encoding.actions import ACTIONS, COLORS
from catangrip.evaluation.harness import evaluate
from catangrip.imitation.cnn import BoardCNNPolicyValueNet, ProductionMLP
from catangrip.imitation.model import load_checkpoint
from catangrip.imitation.train import main

REPO_ROOT = Path(__file__).resolve().parent.parent
N = len(v1.COLUMNS)


def cnn(**kwargs):
    return BoardCNNPolicyValueNet([0.0] * N, [1.0] * N, v1.COLUMNS, hidden_size=8, num_layers=2, **kwargs)


def production_mlp(**kwargs):
    return ProductionMLP([0.0] * N, [1.0] * N, v1.COLUMNS, hidden_size=8, **kwargs)


def midgame_rows(seed=3, ticks=300):
    random.seed(seed)
    np.random.seed(seed)
    game = Game([RandomPlayer(c) for c in list(Color)[:4]], seed=seed)
    for _ in range(ticks):
        if game.winning_color() is not None:
            break
        game.play_tick()
    return torch.as_tensor(np.stack([v1.features(game, c) for c in game.state.colors]), dtype=torch.float32)


def test_each_cnn_head_lands_on_its_own_actions():
    model = cnn()
    victims = (*COLORS, None)
    # Head outputs numbered 0..369 in head order: see where each lands among the actions.
    position = torch.arange(len(ACTIONS)).index_select(0, model.head_to_action).tolist()
    for i, (kind, value) in enumerate(ACTIONS):
        if kind == ActionType.BUILD_SETTLEMENT:
            assert position[i] == value
        elif kind == ActionType.BUILD_CITY:
            assert position[i] == 54 + value
        elif kind == ActionType.BUILD_ROAD:
            assert position[i] == 108 + board.EDGES.index(value)
        elif kind == ActionType.MOVE_ROBBER:
            coordinate, victim = value
            tile = board.TILE_COORDINATES.index(coordinate)
            assert position[i] == 180 + 5 * tile + victims.index(victim)
        else:
            assert position[i] >= 275
    assert sorted(position) == list(range(len(ACTIONS)))


def test_a_settlement_score_depends_on_its_own_spot():
    """The settlement logit of node n reads the CNN at node n's cell, so changing the board far from
    node n changes it less than changing node n's own production."""
    model = cnn()
    x = midgame_rows()[:1].requires_grad_(True)
    settle = {(ActionType.BUILD_SETTLEMENT, n): i for i, (k, n) in enumerate(ACTIONS)
              if k == ActionType.BUILD_SETTLEMENT}
    node = 20
    model(x)["logits"][0, settle[(ActionType.BUILD_SETTLEMENT, node)]].backward()
    near = [t for t in range(board.NUM_TILES) if board.NODE_TILES[node, t]]
    far = [t for t in range(board.NUM_TILES) if t not in near]
    proba = [v1.FEATURE_NAMES.index(f"TILE{t}_PROBA") for t in range(board.NUM_TILES)]
    grad = x.grad[0, proba].abs()
    assert grad[near].mean() > grad[far].mean()


@pytest.mark.parametrize("make", [cnn, production_mlp])
def test_outputs_have_the_mlp_shapes_and_gradients_reach_every_layer(make):
    model = make(auxiliary=True)
    x = midgame_rows()
    out = model(x)
    assert out["logits"].shape == (4, len(ACTIONS)) and out["value"].shape == (4,) and out["points"].shape == (4,)
    (out["logits"].sum() + out["value"].sum() + out["points"].sum()).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_refuses_other_feature_columns():
    with pytest.raises(ValueError, match="v1 feature columns"):
        BoardCNNPolicyValueNet([0.0] * N, [1.0] * N, list(reversed(v1.COLUMNS)))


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


@pytest.mark.parametrize("architecture, network", [("cnn", BoardCNNPolicyValueNet), ("mlp_production", ProductionMLP)])
def test_trains_resumes_loads_and_plays(f_games, tmp_path, architecture, network):
    out = tmp_path / architecture
    common = ["--device", "cpu", "--batch-size", "64", "--skip-test", "--policy-strategy", "action_balanced"]
    main([str(f_games), "--out", str(out), "--architecture", architecture, "--hidden-size", "8",
          "--num-layers", "2", "--epochs", "1", *common])
    model, saved = load_checkpoint(out / "last.pt")
    assert isinstance(model, network) and saved["config"]["architecture"] == architecture
    main([str(f_games), "--resume", str(out / "last.pt"), "--epochs", "2", *common])
    assert load_checkpoint(out / "last.pt")[1]["epoch"] == 2

    spec = "IL:" + os.path.relpath(out / "best.pt").replace("\\", "/")  # relative: specs split at ":"
    games, summary = evaluate(spec, "R", num_games=2, seed=0, workers=1)
    assert summary["games"] == 2
