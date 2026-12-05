"""One-move lookahead with a trained value head, registered as bot code "LA".

This is how F (Catanatron's ValueFunctionPlayer) decides, with a learned value in place
of F's hand-written formula: try every legal move on a copy of the game, score the
position it leads to, and play the best one.

    python scripts/evaluate/evaluate.py --opponents F --games 200 \
        --candidates LA:models/gnn_imitation/best.pt

Score of a legal move a in state s, where s' is the position after playing a:

    score(a) = value(s') + prior * log pi(a | s)

value(s') is the value head's win logit for s', from this player's view (higher means
more likely to win). A move that wins the game outright always scores highest.
pi is the policy head over legal moves at s. With prior = 0 (the default) only the
value head decides; a large prior turns this into the plain "IL" player.

Spec: LA:<checkpoint>, LA:<checkpoint>:<prior>, or LA:<checkpoint>:<prior>:<value checkpoint>.
With a value checkpoint (e.g. one from scripts/train/train_value.py), the policy comes from the
first checkpoint and value(s') from the second. Use a relative checkpoint path on
Windows: the spec parser splits at every ":", including the one in "C:\\".

Same simulator access as F: both execute moves on copies of the real game. Buying a
development card on a copy draws the real next card, so both see which card they would
get. Dice rolls and robber steals are random draws on the copy.
"""

import dataclasses

import numpy as np
from catanatron.gym.envs.action_space import to_action_space
from catanatron.models.player import Player
from catanatron.players import REGISTRY

from catangrip.encoding import v1
from catangrip.encoding.actions import COLORS, relative_action

REGISTRY_KEY = "LA"

_MODELS = {}  # checkpoint path -> model, so each worker process loads a checkpoint once


def _model(path):
    if path not in _MODELS:
        import torch  # imported here so registering the player doesn't load torch

        from catangrip.imitation.model import load_checkpoint

        torch.set_num_threads(1)  # games run in parallel processes; one thread each
        model, checkpoint = load_checkpoint(path)
        if tuple(checkpoint["feature_columns"]) != v1.COLUMNS:
            raise ValueError(f"{path} was trained on different features than catangrip.encoding.v1")
        if checkpoint["config"]["value_target"] != "win":
            raise ValueError(f"{path} has no win-probability value head")
        _MODELS[path] = model
    return _MODELS[path]


def relative_index(action, game, color):
    """Index of a live Catanatron action in the 370-action, mover-relative vocabulary."""
    seating = [c.value for c in game.state.colors]
    absolute = to_action_space(action, COLORS, "BASE")
    return relative_action(absolute, seating, seating.index(color.value))


def move_scores(model, game, color, actions, prior=0.0, value_model=None):
    """score(a) for each action, as in the module docstring. Returns a float64 array.

    value_model, if given, scores the positions; model gives the policy."""
    import torch

    value_model = value_model or model
    afterstates = []
    wins = np.zeros(len(actions), dtype=bool)
    for i, action in enumerate(actions):
        copy = game.copy()
        copy.execute(action)
        wins[i] = copy.winning_color() == color
        afterstates.append(v1.features(copy, color))

    with torch.no_grad():
        x = torch.as_tensor(np.stack(afterstates), dtype=torch.float32)
        scores = value_model(x)["value"].numpy().astype(np.float64)
        if prior:
            logits = model(torch.as_tensor(v1.features(game, color), dtype=torch.float32)[None])
            logits = logits["logits"][0].numpy().astype(np.float64)
            legal = logits[[relative_index(a, game, color) for a in actions]]
            log_pi = legal - legal.max() - np.log(np.exp(legal - legal.max()).sum())
            scores = scores + prior * log_pi
    scores[wins] = np.inf
    return scores


class LookaheadPlayer(Player):
    """Plays the legal move whose resulting position the value head likes best."""

    LABEL = "Value-head lookahead"

    @dataclasses.dataclass(frozen=True)
    class Params:
        # Field order is the positional order: LA:<checkpoint>:<prior>:<value>
        checkpoint: str = ""
        prior: float = 0.0
        #: Optional checkpoint whose value head scores positions (default: checkpoint's own).
        value: str = ""

    def __init__(self, color, params=None):
        super().__init__(color, params)
        if not self.params.checkpoint:
            raise ValueError("LookaheadPlayer needs a checkpoint, e.g. LA:runs/<run>/best.pt")

    def decide(self, game, playable_actions):
        playable_actions = list(playable_actions)
        if len(playable_actions) == 1:
            return playable_actions[0]
        model = _model(self.params.checkpoint)
        value_model = _model(self.params.value) if self.params.value else None
        scores = move_scores(model, game, self.color, playable_actions, self.params.prior,
                             value_model)
        return playable_actions[int(np.argmax(scores))]


if REGISTRY_KEY not in REGISTRY:
    REGISTRY.register(REGISTRY_KEY, LookaheadPlayer)
