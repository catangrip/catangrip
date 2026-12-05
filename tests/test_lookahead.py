"""Tests for catangrip/search/lookahead.py (the "LA" player). Run with: pytest tests/test_lookahead.py

Uses an untrained tiny model in the trainer's checkpoint format (from tests/conftest.py).
"""

import os

import pytest
from catanatron import Color, Game
from catanatron.models.map import build_map
from catanatron.players import REGISTRY

from catangrip.evaluation.harness import evaluate
from catangrip.search.lookahead import LookaheadPlayer, relative_index
from catangrip.encoding.actions import legal_mask_for_game
from conftest import tiny_checkpoint


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    # A relative path: specs split at every ":", so "C:\..." would break on Windows.
    return os.path.relpath(tiny_checkpoint(tmp_path_factory.mktemp("ckpt") / "tiny.pt"))


def game_with(player, seed=3):
    others = [REGISTRY.build("R", c) for c in list(Color)[1:4]]
    return Game([player, *others], seed=seed, catan_map=build_map("BASE"))


def test_registered_and_built_from_a_spec(checkpoint):
    player = REGISTRY.build(f"LA:{checkpoint}:0.5", Color.RED)
    assert isinstance(player, LookaheadPlayer)
    assert player.params.checkpoint == checkpoint and player.params.prior == 0.5


def test_needs_a_checkpoint():
    with pytest.raises(ValueError):
        REGISTRY.build("LA", Color.RED)


def test_relative_index_matches_the_legal_mask(checkpoint):
    player = REGISTRY.build(f"LA:{checkpoint}", Color.RED)
    game = game_with(player)
    for _ in range(300):
        if game.winning_color() is not None:
            break
        if game.state.current_color() == Color.RED:
            mask = legal_mask_for_game(game, Color.RED)
            indices = {relative_index(a, game, Color.RED) for a in game.playable_actions}
            assert indices == set(mask.nonzero()[0])
        game.play_tick()


def test_only_plays_legal_moves(checkpoint):
    player = REGISTRY.build(f"LA:{checkpoint}:1", Color.RED)
    seen = []
    original = player.decide

    def checked(game, playable_actions):
        action = original(game, playable_actions)
        assert action in playable_actions
        seen.append(action)
        return action

    player.decide = checked
    game = game_with(player)
    for _ in range(400):
        if game.winning_color() is not None:
            break
        game.play_tick()
    assert len(seen) > 20


def test_large_prior_plays_like_the_policy(checkpoint):
    """With a huge prior weight the policy decides, so LA makes the IL player's moves."""
    lookahead = REGISTRY.build(f"LA:{checkpoint}:1e6", Color.RED)
    greedy = REGISTRY.build(f"IL:{checkpoint}", Color.RED)
    game = game_with(lookahead)
    compared = 0
    for _ in range(300):
        if game.winning_color() is not None:
            break
        if game.state.current_color() == Color.RED and len(game.playable_actions) > 1:
            actions = list(game.playable_actions)
            assert lookahead.decide(game, actions) == greedy.decide(game, actions)
            compared += 1
        game.play_tick()
    assert compared > 10


def test_runs_in_the_harness_with_parallel_workers(checkpoint):
    games, summary = evaluate(f"LA:{checkpoint}", "R", num_games=4, seed=0, workers=2)
    assert summary["games"] == 4
