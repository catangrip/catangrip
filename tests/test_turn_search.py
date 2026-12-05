"""Tests for catangrip/search/turn_search.py (the "TS" player). Run with: pytest tests/test_turn_search.py

Uses an untrained tiny model in the trainer's checkpoint format (from tests/conftest.py).
"""

import os
import random

import numpy as np
import pytest
from catanatron import Color, Game
from catanatron.models.enums import ActionType
from catanatron.models.map import build_map
from catanatron.players import REGISTRY

from catangrip.evaluation.harness import evaluate
from catangrip.search.lookahead import _model, move_scores
from catangrip.search.turn_search import TurnSearch, TurnSearchPlayer
from conftest import tiny_checkpoint


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    # A relative path: specs split at every ":", so "C:\..." would break on Windows.
    return os.path.relpath(tiny_checkpoint(tmp_path_factory.mktemp("ckpt") / "tiny.pt"))


def game_with(player, seed=3):
    random.seed(seed)
    np.random.seed(seed)
    others = [REGISTRY.build("R", c) for c in list(Color)[1:4]]
    return Game([player, *others], seed=seed, catan_map=build_map("BASE"))


def same_luck(game, *calls):
    """Run each call with the same random state, so moves with random outcomes (dice, steals)
    are sampled alike in each. Copies of a game share its RNG, and steals use the global one."""
    states = game.state.random.getstate(), random.getstate()
    results = []
    for call in calls:
        game.state.random.setstate(states[0])
        random.setstate(states[1])
        results.append(call())
    return results


def red_decisions(player, ticks=400, min_actions=2):
    """Play a game, yielding (game, actions) at each RED decision with several legal moves."""
    game = game_with(player)
    for _ in range(ticks):
        if game.winning_color() is not None:
            return
        if game.state.current_color() == Color.RED and len(game.playable_actions) >= min_actions:
            yield game, list(game.playable_actions)
        game.play_tick()


def test_registered_and_built_from_a_spec(checkpoint):
    player = REGISTRY.build(f"TS:{checkpoint}:0.5:3:4", Color.RED)
    assert isinstance(player, TurnSearchPlayer)
    assert (player.params.checkpoint, player.params.prior, player.params.k, player.params.depth) \
        == (checkpoint, 0.5, 3, 4)


def test_needs_a_checkpoint_and_a_positive_budget(checkpoint):
    with pytest.raises(ValueError):
        REGISTRY.build("TS", Color.RED)
    with pytest.raises(ValueError):
        REGISTRY.build(f"TS:{checkpoint}:0.25:0:2", Color.RED)


def test_depth_1_is_LA(checkpoint):
    """With depth 1 nothing is searched below the root, so the scores are LA's."""
    model = _model(checkpoint)
    compared = 0
    for game, actions in red_decisions(REGISTRY.build(f"TS:{checkpoint}:0.25:5:1", Color.RED)):
        ts, la = same_luck(
            game,
            lambda: TurnSearch(model, Color.RED, 0.25, 5, 1).root_scores(game, actions),
            lambda: move_scores(model, game, Color.RED, actions, 0.25),
        )
        np.testing.assert_allclose(ts, la)
        compared += 1
    assert compared > 10


def test_deeper_search_scores_more_positions_and_changes_only_expanded_moves(checkpoint):
    model = _model(checkpoint)
    deeper_somewhere = False
    for game, actions in red_decisions(REGISTRY.build(f"TS:{checkpoint}:0.25:3:3", Color.RED)):
        shallow = TurnSearch(model, Color.RED, 0.25, 3, 1)
        deep = TurnSearch(model, Color.RED, 0.25, 3, 3)
        s1, s3 = same_luck(
            game, lambda: shallow.root_scores(game, actions), lambda: deep.root_scores(game, actions)
        )
        assert deep.evaluations >= shallow.evaluations == len(actions)
        changed = np.flatnonzero(~np.isclose(s1, s3))
        assert len(changed) <= 3  # only the k best root moves are searched deeper
        for i in changed:  # ... and never one that ends our turn
            assert actions[i].action_type != ActionType.END_TURN
        deeper_somewhere |= deep.evaluations > shallow.evaluations
    assert deeper_somewhere


def test_search_stops_at_the_end_of_our_turn(checkpoint):
    """node_value never scores a position below one where it's another player's turn."""
    model = _model(checkpoint)
    search = TurnSearch(model, Color.RED, 0.25, 4, 4)
    original = search.node_value
    visited = []

    def recorded(game, depth):
        assert search.ours(game)
        visited.append(depth)
        return original(game, depth)

    search.node_value = recorded
    for game, actions in red_decisions(REGISTRY.build(f"TS:{checkpoint}", Color.RED), ticks=300):
        search.root_scores(game, actions)
    assert visited and min(visited) >= 1


def test_only_plays_legal_moves(checkpoint):
    player = REGISTRY.build(f"TS:{checkpoint}:0.25:3:3", Color.RED)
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
    """With a huge prior weight the policy decides at the root, so TS makes the IL player's moves."""
    greedy = REGISTRY.build(f"IL:{checkpoint}", Color.RED)
    search_player = REGISTRY.build(f"TS:{checkpoint}:1e6:3:3", Color.RED)
    compared = 0
    for game, actions in red_decisions(search_player, ticks=300):
        assert search_player.decide(game, actions) == greedy.decide(game, actions)
        compared += 1
    assert compared > 10


def test_runs_in_the_harness_with_parallel_workers(checkpoint):
    games, summary = evaluate(f"TS:{checkpoint}:0.25:3:2", "R", num_games=4, seed=0, workers=2)
    assert summary["games"] == 4
