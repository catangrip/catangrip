"""One-move lookahead with a learned value function, registered as "ILV".

This is Catanatron's ValueFunctionPlayer (F) with its hand-tuned scoring formula swapped for
the value head of one of our checkpoints. For each legal move: play it on a copy of the game,
then score the resulting state from this player's view with the value head (predicted
probability of winning). Play the move with the highest score. A move that wins the game on
the spot always scores highest.

    python scripts/evaluate/evaluate.py --candidates ILV:runs/<run>/best.pt --opponents F --games 400
    python scripts/evaluate/evaluate.py --candidates ILV:runs/<run>/best.pt:current ...   # see end_turn

Like F, playing a move with a random outcome (rolling the dice, buying a dev card, stealing)
on a copy samples one outcome, so those moves are scored on a single sample.

The value head was trained only on states where it's the encoded player's turn. After
END_TURN it's someone else's turn, so that score is outside the training distribution, and
with the default end_turn="after" the player passes up builds it can afford. With
end_turn="current", END_TURN is scored by the state before it (still this player's turn),
i.e. "the position as it stands". See docs/search.md.
"""

import dataclasses
from typing import Literal

import numpy as np
from catanatron.models.enums import ActionType
from catanatron.models.player import Player
from catanatron.players import REGISTRY

from catangrip.encoding import v1
from catangrip.evaluation.players import _model

REGISTRY_KEY = "ILV"


class ValueSearchPlayer(Player):
    """Plays the legal move whose resulting state our value head rates most likely to win."""

    LABEL = "Value-head lookahead"

    @dataclasses.dataclass(frozen=True)
    class Params:
        # Positional order: ILV:<checkpoint>:<end_turn>
        checkpoint: str = ""
        #: How to score END_TURN: the state after it ("after", another player's turn) or the
        #: state before it ("current", still this player's turn).
        end_turn: Literal["after", "current"] = "after"

    def __init__(self, color, params=None):
        super().__init__(color, params)
        if not self.params.checkpoint:
            raise ValueError("ValueSearchPlayer needs a checkpoint, e.g. ILV:runs/<run>/best.pt")

    def scores(self, game, playable_actions):
        """Predicted win probability after each action, from this player's view."""
        import torch

        model = _model(self.params.checkpoint)
        rows, wins = [], []
        for action in playable_actions:
            if action.action_type == ActionType.END_TURN and self.params.end_turn == "current":
                wins.append(False)
                rows.append(v1.features(game, self.color))
                continue
            after = game.copy()
            after.execute(action)
            wins.append(after.winning_color() == self.color)
            rows.append(v1.features(after, self.color))
        x = torch.as_tensor(np.stack(rows), dtype=torch.float32)
        with torch.no_grad():
            p = model.win_probability(model(x)["value"]).numpy().astype(np.float64)
        p[np.array(wins)] = np.inf
        return p

    def decide(self, game, playable_actions):
        playable_actions = list(playable_actions)
        if len(playable_actions) == 1:
            return playable_actions[0]
        return playable_actions[int(np.argmax(self.scores(game, playable_actions)))]


if REGISTRY_KEY not in REGISTRY:
    REGISTRY.register(REGISTRY_KEY, ValueSearchPlayer)
