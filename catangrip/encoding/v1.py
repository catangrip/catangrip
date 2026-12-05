"""State features v1: a 4-player Catanatron game state -> 1,002 numbers, from one player's view.

Usage:
    from catangrip.encoding import v1

    x = v1.features(game, color)    # (1002,) float64, in v1.FEATURE_NAMES order

These are exactly the dataset's F_* columns (v1.COLUMNS) in the same units, so a model trained
on the raw dataset can be fed v1.features() in a live game (search, RL, evaluation) unchanged.
Models normalize inputs themselves: Deepro's checkpoints store the training mean and std
(catangrip/imitation/model.py). tests/test_encoding_v1.py checks the match with the
dataset, and that every published checkpoint's feature_columns equal v1.COLUMNS.

WHAT IS IN IT
    Catanatron's create_sample() features, in get_feature_ordering() order (sorted by name).
    The player being encoded is always P0; the others are P1..P3 in turn order after P0.

        P0 only        own hand: resources and dev cards by type, actual VPs (includes hidden
                       VP cards), whether a dev card was played this turn
        P0..P3         public VPs, roads/settlements/cities left, longest road length, has
                       army / road / rolled, dev cards played by type, total resource and dev
                       card counts in hand (counts only, never which cards)
        board          tile resource, probability (pips / 36) and robber; port types; every
                       player's settlements, cities and roads (one flag per node or edge per player)
        game           bank resource counts, dev cards left in the deck, whether the current
                       decision is moving the robber or discarding

    Nothing an opponent keeps hidden is encoded: not which resources or dev cards they hold,
    and not the order of the dev card deck. The tests change each of those and check the
    vector stays the same. Bank counts are included; with your own hand they tell you how many
    of each resource the opponents hold in total (not who holds what), which is public at a
    real table too.

    Not in v1: Catanatron's hand-built production, reachability and expansion features (its
    features.py has them switched off, so they're not in the datasets either), and the board
    tensor. Adding them means a v2.

    Units: as Catanatron produces them. scripts/data/inspect_dataset.py stores the same values as
    uint8 with tile probabilities as pips (x 36); v1.features() does not.

FROZEN
    Once the team signs off, don't change this file: any change to the features or their order
    goes in a new v2.py. FEATURE_NAMES_SHA256 pins the feature list, so a Catanatron update
    that changes create_sample() fails the tests instead of silently shifting columns.

The action space that goes with it is catangrip/encoding/actions.py.
"""

import hashlib

import numpy as np
from catanatron.features import create_sample, get_feature_ordering

NUM_PLAYERS = 4
MAP_TYPE = "BASE"

FEATURE_NAMES = tuple(get_feature_ordering(NUM_PLAYERS, MAP_TYPE))
COLUMNS = tuple(f"F_{name}" for name in FEATURE_NAMES)  # dataset column names
NUM_FEATURES = len(FEATURE_NAMES)  # 1002

# Hash of the feature list; tests fail if Catanatron's features change. Don't update it by hand.
FEATURE_NAMES_SHA256 = "96c7ed36f3a32c3f9df567c85cca077284b06614d073271c8af29424abdb5618"


def feature_names_sha256(names=FEATURE_NAMES):
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def features(game, color):
    """Features of `game` from `color`'s view: (1002,) float64, same values as the dataset row."""
    if len(game.state.colors) != NUM_PLAYERS:
        raise ValueError(f"encoder v1 is for {NUM_PLAYERS}-player games, got {len(game.state.colors)}")
    sample = create_sample(game, color)
    return np.array([float(sample[name]) for name in FEATURE_NAMES])
