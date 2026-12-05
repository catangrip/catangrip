"""Tests for state encoder v1 (catangrip/encoding/v1.py).

Run from the repo root:
    pytest tests/test_encoding_v1.py

What they check:
    - no hidden information: changing what an opponent keeps secret (which resources and dev
      cards they hold, the dev deck order) never changes the vector
    - the vector is from the mover's view: P1 for one player is P0 for the next player
    - a live game encodes to exactly the same numbers as the dataset row for that state
    - the feature list is pinned, and the published checkpoints were trained on exactly it

States come from a few games of WeightedRandom bots, which take about a second in total.
"""

import random
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from catanatron import Game
from catanatron.game import GameAccumulator
from catanatron.models.enums import DEVELOPMENT_CARDS, RESOURCES, VICTORY_POINT
from catanatron.models.map import build_map
from catanatron.players import REGISTRY
from catanatron.state_functions import player_key

from catangrip.encoding import v1

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "data"))
from generate_dataset import _KeepResults  # noqa: E402

GAME_SEEDS = [1, 2, 3]
SNAPSHOT_EVERY = 20  # ticks between saved states


def new_game(seed):
    random.seed(seed)
    np.random.seed(seed)
    players = REGISTRY.build_all(["W", "W", "W", "W"])
    return Game(players, seed=seed, catan_map=build_map(v1.MAP_TYPE))


def play_snapshots(seed):
    """Copies of the game every SNAPSHOT_EVERY ticks, from the start until it ends."""
    game = new_game(seed)
    snapshots = []
    tick = 0
    while game.winning_color() is None and game.state.num_turns < 1000:
        if tick % SNAPSHOT_EVERY == 0:
            snapshots.append(game.copy())
        game.play_tick()
        tick += 1
    return snapshots


@pytest.fixture(scope="module")
def states():
    snapshots = [s for seed in GAME_SEEDS for s in play_snapshots(seed)]
    assert len(snapshots) > 30
    return snapshots


def opponents(game, color):
    return [c for c in game.state.colors if c != color]


# --- Hidden information ---------------------------------------------------------------------


def reshuffle_resources(game, color, rng):
    """Give `color` a different mix of resources with the same total."""
    ps, key = game.state.player_state, player_key(game.state, color)
    total = sum(ps[f"{key}_{r}_IN_HAND"] for r in RESOURCES)
    counts = rng.multinomial(total, [1 / len(RESOURCES)] * len(RESOURCES))
    for r, n in zip(RESOURCES, counts):
        ps[f"{key}_{r}_IN_HAND"] = int(n)


def reshuffle_dev_cards(game, color, rng):
    """Give `color` a different mix of unplayed dev cards with the same total.

    Hidden VP cards count toward actual (not public) victory points, so those are kept consistent.
    """
    ps, key = game.state.player_state, player_key(game.state, color)
    total = sum(ps[f"{key}_{d}_IN_HAND"] for d in DEVELOPMENT_CARDS)
    old_vp = ps[f"{key}_{VICTORY_POINT}_IN_HAND"]
    counts = rng.multinomial(total, [1 / len(DEVELOPMENT_CARDS)] * len(DEVELOPMENT_CARDS))
    for d, n in zip(DEVELOPMENT_CARDS, counts):
        ps[f"{key}_{d}_IN_HAND"] = int(n)
    ps[f"{key}_ACTUAL_VICTORY_POINTS"] += ps[f"{key}_{VICTORY_POINT}_IN_HAND"] - old_vp


def test_opponent_hands_and_dev_deck_are_hidden(states):
    rng = np.random.default_rng(0)
    checked = 0
    for game in states:
        for color in game.state.colors:
            before = v1.features(game, color)
            changed = game.copy()
            for opp in opponents(game, color):
                reshuffle_resources(changed, opp, rng)
                reshuffle_dev_cards(changed, opp, rng)
            rng.shuffle(changed.state.development_listdeck)
            np.testing.assert_array_equal(v1.features(changed, color), before)
            checked += 1
    assert checked == 4 * len(states)


def test_some_hidden_changes_actually_happened(states):
    """Guard for the test above: the reshuffles must change the real state, not be no-ops."""
    rng = np.random.default_rng(0)
    game = max(states, key=lambda g: g.state.num_turns)  # late game: opponents hold cards
    color = game.state.colors[0]
    changed = game.copy()
    for opp in opponents(game, color):
        reshuffle_resources(changed, opp, rng)
    assert changed.state.player_state != game.state.player_state


def test_own_hand_is_visible(states):
    """Control: the same reshuffle applied to the encoded player does change the vector."""
    rng = np.random.default_rng(0)
    differs = 0
    for game in states:
        color = game.state.current_color()
        changed = game.copy()
        reshuffle_resources(changed, color, rng)
        if changed.state.player_state != game.state.player_state:
            differs += 1
            assert not np.array_equal(v1.features(changed, color), v1.features(game, color))
    assert differs > 0


def test_opponent_card_counts_are_visible(states):
    """Control: how many cards an opponent holds is public, and is encoded."""
    game = states[-1]
    color = game.state.colors[0]
    opp = game.state.colors[1]  # P1 from color's view
    changed = game.copy()
    key = player_key(changed.state, opp)
    changed.state.player_state[f"{key}_WOOD_IN_HAND"] += 1
    x = v1.features(changed, color)
    i = v1.FEATURE_NAMES.index("P1_NUM_RESOURCES_IN_HAND")
    assert x[i] == v1.features(game, color)[i] + 1


# --- Perspective ----------------------------------------------------------------------------

# Per-player features that every player sees the same way, so they must rotate with the view.
PUBLIC_PER_PLAYER = re.compile(
    r"P(\d)_(PUBLIC_VPS|HAS_ARMY|HAS_ROAD|ROADS_LEFT|SETTLEMENTS_LEFT|CITIES_LEFT|HAS_ROLLED"
    r"|LONGEST_ROAD_LENGTH|NUM_RESOURCES_IN_HAND|NUM_DEVS_IN_HAND|[A-Z_]+_PLAYED)"
)
BOARD_PER_PLAYER = re.compile(r"(NODE\d+|EDGE\(\d+, \d+\))_P(\d)_(SETTLEMENT|CITY|ROAD)")


def test_encoded_player_is_p0_and_others_follow_in_turn_order(states):
    """From seat j's view, P{i} is seat (j + i) % 4. Check public features agree across views."""
    index = {name: k for k, name in enumerate(v1.FEATURE_NAMES)}
    for game in states:
        colors = game.state.colors
        views = [v1.features(game, c) for c in colors]
        for name, k in index.items():
            if m := PUBLIC_PER_PLAYER.fullmatch(name):
                i, rest = int(m[1]), m[2]
                rename = lambda p: f"P{p}_{rest}"  # noqa: E731
            elif m := BOARD_PER_PLAYER.fullmatch(name):
                place, i, kind = m[1], int(m[2]), m[3]
                rename = lambda p: f"{place}_P{p}_{kind}"  # noqa: E731
            else:
                continue
            # Seat (j + i) % 4 is P{i} from seat j's view and P0 from its own view.
            for j in range(len(colors)):
                own = views[(j + i) % len(colors)][index[rename(0)]]
                assert views[j][k] == own, (name, j)


# --- Dataset consistency --------------------------------------------------------------------


class _RecordRaw(GameAccumulator):
    """Encodes each state the way the dataset generator sees it: before the move, mover's view."""

    def before(self, game):
        self.rows = []

    def step(self, game_before_action, action):
        self.rows.append(v1.features(game_before_action, action.color))


def test_live_encoding_matches_dataset_rows(tmp_path):
    """Play one game through the real generator code path and compare row by row."""
    for seed in range(10, 20):  # first seed whose game finishes (truncated games have no rows)
        game = new_game(seed)
        dataset_acc = _KeepResults(game.state.colors, v1.MAP_TYPE, include_board_tensor=False)
        live_acc = _RecordRaw()
        game.play(accumulators=[dataset_acc, live_acc])
        if game.winning_color() is not None:
            break
    else:
        pytest.fail("no finished game in 10 seeds")

    path = tmp_path / "game.parquet"
    dataset_acc.results["main_df"].to_parquet(path, index=False)  # as generate_dataset.py writes it
    table = pq.read_table(path)
    assert tuple(c for c in table.column_names if c.startswith("F_")) == v1.COLUMNS
    stored = np.column_stack([table.column(c).to_numpy() for c in v1.COLUMNS])

    live = np.stack(live_acc.rows)
    assert stored.shape == live.shape == (len(game.state.action_records), v1.NUM_FEATURES)
    np.testing.assert_array_equal(stored, live)


PILOT = REPO_ROOT / "data" / "raw" / "pilot_4p"


@pytest.mark.skipif(not PILOT.exists(), reason="pilot dataset not generated")
def test_pilot_dataset_columns_match_encoder():
    path = next(PILOT.glob("*/parquet/*.parquet"))
    columns = [c for c in pq.read_schema(path).names if c.startswith("F_")]
    assert tuple(columns) == v1.COLUMNS


# --- Feature list and scales ----------------------------------------------------------------


def test_feature_list_is_pinned():
    assert v1.NUM_FEATURES == 1002
    assert v1.feature_names_sha256() == v1.FEATURE_NAMES_SHA256, (
        "Catanatron's feature list changed. Encoder v1 is frozen: make a v2 instead of editing v1."
    )


def test_features_are_finite_and_non_negative(states):
    x = np.stack([v1.features(g, c) for g in states for c in g.state.colors])
    assert np.isfinite(x).all() and x.min() >= 0


CHECKPOINTS = sorted((REPO_ROOT / "models").glob("*/*.pt"))


@pytest.mark.skipif(not CHECKPOINTS, reason="no published checkpoints")
@pytest.mark.parametrize("path", CHECKPOINTS, ids=lambda p: p.parent.name)
def test_published_checkpoints_use_v1_features(path):
    """The hidden-information tests above cover what these models see."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    assert tuple(checkpoint["feature_columns"]) == v1.COLUMNS
