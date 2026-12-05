"""Tests for catangrip/evaluation/players.py (the "IL" player).

Run from the repo root:
    pytest tests/test_players.py

Uses an untrained tiny model in the trainer's checkpoint format against Random bots, plus a
short run of a published checkpoint, so it takes a few seconds.
"""

import os
from pathlib import Path

import pytest
from catanatron import Color, Game
from catanatron.models.map import build_map
from catanatron.players import REGISTRY

from conftest import tiny_checkpoint

from catangrip.encoding import v1
from catangrip.evaluation.harness import evaluate
from catangrip.evaluation.players import ModelPlayer

REPO_ROOT = Path(__file__).resolve().parent.parent
PUBLISHED = REPO_ROOT / "models" / "gnn_imitation" / "best.pt"


def spec_path(path):
    """A path that can go in a bot spec like "IL:<path>".

    Specs split on ":", so an absolute Windows path ("C:\\...") would split at the drive letter.
    A relative path with forward slashes works on every OS.
    """
    return os.path.relpath(path).replace("\\", "/")


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return spec_path(tiny_checkpoint(tmp_path_factory.mktemp("ckpt") / "tiny.pt"))


def test_registered_and_built_from_a_spec(checkpoint):
    player = REGISTRY.build(f"IL:{checkpoint}:0.5", Color.RED)
    assert isinstance(player, ModelPlayer)
    assert player.params.checkpoint == str(checkpoint) and player.params.temperature == 0.5


def test_needs_a_checkpoint():
    with pytest.raises(ValueError):
        REGISTRY.build("IL", Color.RED)


def test_rejects_a_checkpoint_with_other_features(tmp_path):
    path = tiny_checkpoint(tmp_path / "other.pt", feature_columns=v1.COLUMNS[:-1] + ("F_SOMETHING",))
    player = REGISTRY.build(f"IL:{spec_path(path)}", Color.RED)
    game = Game([player, *(REGISTRY.build("R", c) for c in list(Color)[1:4])], seed=1)
    with pytest.raises(ValueError, match="different features"):
        while True:
            game.play_tick()


@pytest.mark.parametrize("temperature", [0, 1])
def test_only_plays_legal_moves(checkpoint, temperature):
    model = REGISTRY.build(f"IL:{checkpoint}:{temperature}", Color.RED)
    seen = []
    original = model.decide

    def checked(game, playable_actions):
        action = original(game, playable_actions)
        assert action in playable_actions
        seen.append(action)
        return action

    model.decide = checked
    others = [REGISTRY.build("R", c) for c in list(Color)[1:4]]
    game = Game([model, *others], seed=3, catan_map=build_map("BASE"))
    for _ in range(400):
        if game.winning_color() is not None:
            break
        game.play_tick()
    assert len(seen) > 20 and model.fallbacks == 0


def test_runs_in_the_harness_with_parallel_workers(checkpoint):
    games, summary = evaluate(f"IL:{checkpoint}", "R", num_games=4, seed=0, workers=2)
    assert summary["games"] == 4


@pytest.mark.skipif(not PUBLISHED.exists(), reason="published checkpoint not present")
def test_published_checkpoint_beats_random_bots():
    """The imitation GNN beats random bots almost always; 6 of 8 is a loose floor."""
    games, summary = evaluate(f"IL:{spec_path(PUBLISHED)}", "R", num_games=8, seed=0, workers=4)
    assert summary["wins"] >= 6
