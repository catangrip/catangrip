"""Tests for catangrip/search/value_player.py (the "ILV" player).

Run from the repo root:
    pytest tests/test_value_player.py

Uses an untrained tiny model, and a stand-in value function, against Random bots.
"""

import random

import numpy as np
import pytest
import torch
from catanatron import Color, Game
from catanatron.models.actions import generate_playable_actions
from catanatron.models.enums import ActionType
from catanatron.models.map import build_map
from catanatron.players import REGISTRY
from catanatron.state_functions import get_actual_victory_points, player_key

from conftest import tiny_checkpoint

import catangrip.evaluation.players as players
from catangrip.encoding import v1
from catangrip.evaluation.harness import evaluate
from catangrip.search.value_player import ValueSearchPlayer


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return tiny_checkpoint(tmp_path_factory.mktemp("ckpt") / "tiny.pt")


def random_opponents():
    return [REGISTRY.build("R", c) for c in list(Color)[1:4]]


def test_registered_and_built_from_a_spec(checkpoint):
    player = REGISTRY.build(f"ILV:{checkpoint}", Color.RED)
    assert isinstance(player, ValueSearchPlayer) and player.params.checkpoint == str(checkpoint)
    with pytest.raises(ValueError):
        REGISTRY.build("ILV", Color.RED)


def test_only_plays_legal_moves(checkpoint):
    player = REGISTRY.build(f"ILV:{checkpoint}", Color.RED)
    seen = []
    original = player.decide

    def checked(game, playable_actions):
        action = original(game, playable_actions)
        assert action in playable_actions
        seen.append(action)
        return action

    player.decide = checked
    game = Game([player, *random_opponents()], seed=3, catan_map=build_map("BASE"))
    for _ in range(300):
        if game.winning_color() is not None:
            break
        game.play_tick()
    assert len(seen) > 20


class _VPModel(torch.nn.Module):
    """Stand-in value head: 'win probability' rises with the encoded player's actual VPs."""

    def __init__(self):
        super().__init__()
        self.vps = v1.FEATURE_NAMES.index("P0_ACTUAL_VPS")

    def forward(self, x):
        return {"value": x[:, self.vps] - 5.0}

    def win_probability(self, value):
        return torch.sigmoid(value)


def red_can_build_a_city(player, seed):
    """A game at the point where RED has rolled and holds the cards for a city.

    Random play alone may never get RED there, so RED is handed 2 wheat and 3 ore.
    """
    random.seed(seed)  # the Random bots use the global RNG
    np.random.seed(seed)
    game = Game([player, *random_opponents()], seed=seed, catan_map=build_map("BASE"))
    while not (game.state.current_color() == Color.RED and not game.state.is_initial_build_phase
               and any(a.action_type == ActionType.END_TURN for a in game.playable_actions)):
        game.play_tick()
        assert game.winning_color() is None
    key = player_key(game.state, Color.RED)
    game.state.player_state[f"{key}_WHEAT_IN_HAND"] += 2
    game.state.player_state[f"{key}_ORE_IN_HAND"] += 3
    game.playable_actions = generate_playable_actions(game.state)
    assert any(a.action_type == ActionType.BUILD_CITY for a in game.playable_actions)
    return game


@pytest.mark.parametrize("seed", [5, 6, 7])
def test_picks_the_move_its_value_function_rates_highest(checkpoint, monkeypatch, seed):
    """With a value that only counts VPs, a VP-gaining build beats every other move."""
    monkeypatch.setitem(players._MODELS, str(checkpoint), _VPModel())
    player = REGISTRY.build(f"ILV:{checkpoint}", Color.RED)
    game = red_can_build_a_city(player, seed)
    choice = player.decide(game, game.playable_actions)
    assert choice.action_type in {ActionType.BUILD_CITY, ActionType.BUILD_SETTLEMENT}, choice


@pytest.mark.parametrize("seed", [5, 6, 7])
def test_a_winning_move_always_scores_highest(checkpoint, seed):
    """Make RED the only player one VP from winning, then check the scores."""
    player = REGISTRY.build(f"ILV:{checkpoint}", Color.RED)
    game = red_can_build_a_city(player, seed)
    top = max(get_actual_victory_points(game.state, c) for c in game.state.colors)
    game.state.player_state[f"{player_key(game.state, Color.RED)}_ACTUAL_VICTORY_POINTS"] = top + 1
    game.vps_to_win = top + 2
    builds = {ActionType.BUILD_SETTLEMENT, ActionType.BUILD_CITY}
    actions = list(game.playable_actions)
    scores = player.scores(game, actions)
    for action, score in zip(actions, scores):
        if action.action_type in builds:
            assert np.isinf(score), action  # +1 VP: wins
        elif action.action_type != ActionType.BUY_DEVELOPMENT_CARD:  # could draw a VP card
            assert np.isfinite(score), action
    assert actions[int(np.argmax(scores))].action_type in builds


def test_end_turn_current_scores_the_state_before_it(checkpoint):
    player = REGISTRY.build(f"ILV:{checkpoint}:current", Color.RED)
    assert player.params.end_turn == "current"
    game = red_can_build_a_city(player, 5)
    actions = list(game.playable_actions)
    end_turn = next(i for i, a in enumerate(actions) if a.action_type == ActionType.END_TURN)
    expected = players._model(str(checkpoint))
    x = torch.as_tensor(v1.features(game, Color.RED), dtype=torch.float32)[None]
    with torch.no_grad():
        p = expected.win_probability(expected(x)["value"]).item()
    assert player.scores(game, actions)[end_turn] == pytest.approx(p)
    with pytest.raises(Exception):
        REGISTRY.build(f"ILV:{checkpoint}:sometimes", Color.RED)


def test_runs_in_the_harness_with_parallel_workers(checkpoint):
    games, summary = evaluate(f"ILV:{checkpoint}", "R", num_games=4, seed=0, workers=2)
    assert summary["games"] == 4
