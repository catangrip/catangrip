"""Search over the rest of our own turn with a trained policy and value, registered as "TS".

LA (lookahead.py) looks one move ahead: it plays each legal move on a copy of the game and
scores the position by value(s') + prior * log pi(a | s). A Catan turn, though, is a chain of
our own decisions after the dice roll (trade, then build; road, then settlement), and LA judges
each link alone. TS looks further down that chain:

    score(a) = prior * log pi(a | s) + V(s_a, depth - 1)

    V(s, d) = value(s)                           if d == 0, the game is over, or it's not our turn
            = V(s_c*, d - 1), where c* = argmax over the policy's top-k moves c at s of
                                         prior * log pi(c | s) + V(s_c, d - 1)

So at every node of our turn we choose the way LA chooses (value plus the policy prior), but a
root move is scored by the value of the position at the end of the best continuation, not by
a sum of log-probabilities along the way. Depth counts our own moves, the root move included:
depth 1 is exactly LA. A move that wins the game on the spot always scores highest.

- At the root every legal move gets LA's score; the k best by that score are searched deeper.
- Below the root only the policy's top-k moves are tried (a budget knob, with depth).
- Like LA and F: moves with random outcomes (buying a development card, the robber's steal)
  are played once on a copy, which draws the real next card. The turn ends at END_TURN, so the
  dice are never inside the search.

Spec: TS:<checkpoint>:<prior>:<k>:<depth>[:<value checkpoint>], e.g.
TS:models/gnn_imitation/best.pt:0.25:5:2. With a value checkpoint (scripts/train/train_value.py),
the policy comes from the first checkpoint and the value from the second.
"""

import dataclasses

import numpy as np
from catanatron.models.player import Player
from catanatron.players import REGISTRY

from catangrip.encoding import v1
from catangrip.search.lookahead import _model, relative_index

REGISTRY_KEY = "TS"


def _values(model, games, color):
    """The value head's win logit for each game, from `color`'s view."""
    import torch

    x = torch.as_tensor(np.stack([v1.features(g, color) for g in games]), dtype=torch.float32)
    with torch.no_grad():
        return model(x)["value"].numpy().astype(np.float64)


def _log_policy(model, game, color, actions):
    """log pi(a | s) over the legal `actions` at `game`, for the player to move."""
    import torch

    x = torch.as_tensor(v1.features(game, color), dtype=torch.float32)[None]
    with torch.no_grad():
        logits = model(x)["logits"][0].numpy().astype(np.float64)
    legal = logits[[relative_index(a, game, color) for a in actions]]
    legal = legal - legal.max()
    return legal - np.log(np.exp(legal).sum())


def _play(game, action):
    copy = game.copy()
    copy.execute(action)
    return copy


class TurnSearch:
    """The search itself, separate from the Player so tests can call it directly."""

    def __init__(self, model, color, prior, k, depth, value_model=None):
        self.model, self.color = model, color
        self.value_model = value_model or model
        self.prior, self.k, self.depth = prior, k, depth
        self.evaluations = 0  # positions scored by the value head, for measuring cost

    def ours(self, game):
        return game.winning_color() is None and game.state.current_color() == self.color

    def root_scores(self, game, actions):
        children = [_play(game, a) for a in actions]
        wins = np.array([c.winning_color() == self.color for c in children])
        log_pi = _log_policy(self.model, game, self.color, actions)
        values = _values(self.value_model, children, self.color)
        self.evaluations += len(children)
        scores = values + self.prior * log_pi
        if self.depth > 1 and not wins.any():
            for i in np.argsort(-scores)[: self.k]:
                if self.ours(children[i]):
                    scores[i] = self.prior * log_pi[i] + self.node_value(children[i], self.depth - 1)
        scores[wins] = np.inf
        return scores

    def node_value(self, game, depth):
        """V(game, depth) from the module docstring; it's our turn at `game` and depth >= 1."""
        actions = list(game.playable_actions)
        log_pi = _log_policy(self.model, game, self.color, actions)
        top = np.argsort(-log_pi)[: self.k]
        children = [_play(game, actions[i]) for i in top]
        if any(c.winning_color() == self.color for c in children):
            return np.inf
        values = _values(self.value_model, children, self.color)
        self.evaluations += len(children)
        if depth > 1:
            for j, child in enumerate(children):
                if self.ours(child):
                    values[j] = self.node_value(child, depth - 1)
        best = int(np.argmax(values + self.prior * log_pi[top]))
        return values[best]


class TurnSearchPlayer(Player):
    """Plays the move whose best continuation within our turn the value head likes most."""

    LABEL = "Turn search"

    @dataclasses.dataclass(frozen=True)
    class Params:
        # Field order is the positional order: TS:<checkpoint>:<prior>:<k>:<depth>
        checkpoint: str = ""
        prior: float = 0.25
        k: int = 5
        depth: int = 2
        #: Optional checkpoint whose value head scores positions (default: checkpoint's own).
        value: str = ""

    def __init__(self, color, params=None):
        super().__init__(color, params)
        if not self.params.checkpoint:
            raise ValueError("TurnSearchPlayer needs a checkpoint, e.g. TS:runs/<run>/best.pt")
        if self.params.k < 1 or self.params.depth < 1:
            raise ValueError("TS needs k >= 1 and depth >= 1")

    def decide(self, game, playable_actions):
        playable_actions = list(playable_actions)
        if len(playable_actions) == 1:
            return playable_actions[0]
        p = self.params
        value_model = _model(p.value) if p.value else None
        search = TurnSearch(_model(p.checkpoint), self.color, p.prior, p.k, p.depth, value_model)
        return playable_actions[int(np.argmax(search.root_scores(game, playable_actions)))]


if REGISTRY_KEY not in REGISTRY:
    REGISTRY.register(REGISTRY_KEY, TurnSearchPlayer)
