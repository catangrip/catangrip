"""A Catanatron player that plays from a trained policy/value checkpoint, registered as "IL".

Use it like any bot code in the evaluation harness:
    python scripts/evaluate/evaluate.py --candidates IL:models/gnn_imitation/best.pt \
        --opponents R W F --games 200
    python scripts/evaluate/evaluate.py --candidates IL:<checkpoint>:0.5 ...   # sample, temperature 0.5

or directly:
    from catangrip.evaluation.players import ModelPlayer
    player = ModelPlayer(Color.RED, ModelPlayer.Params(checkpoint="runs/.../best.pt"))

Checkpoints: the imitation trainer's (scripts/train/train_imitation.py, loaded with
catangrip.imitation.model.load_checkpoint). The model normalizes its own inputs.

Each decision: take the state features from this player's view (catangrip.encoding.v1), score
the 370 actor-relative actions (catangrip.encoding.actions) with the policy head, drop the
illegal ones, and play the highest-scoring legal action (greedy). With temperature > 0 it
samples from the softmax over legal actions instead, using NumPy's global RNG, which the
harness seeds per game.
"""

import dataclasses

import numpy as np
from catanatron.models.player import Player
from catanatron.players import REGISTRY

from catangrip.encoding import v1
from catangrip.encoding.actions import decode_action, legal_mask_for_game

REGISTRY_KEY = "IL"

_MODELS = {}  # checkpoint path -> model, so each worker process loads a checkpoint once


def _model(path):
    if path not in _MODELS:
        import torch  # imported here so registering the player doesn't load torch

        from catangrip.imitation.model import load_checkpoint

        torch.set_num_threads(1)  # games run in parallel processes; one thread each
        model, checkpoint = load_checkpoint(path)
        if tuple(checkpoint["feature_columns"]) != v1.COLUMNS:
            raise ValueError(f"{path} was trained on different features than catangrip.encoding.v1")
        _MODELS[path] = model
    return _MODELS[path]


class ModelPlayer(Player):
    """Plays the legal action our policy network scores highest (or samples, with temperature)."""

    LABEL = "Imitation model"

    @dataclasses.dataclass(frozen=True)
    class Params:
        # Field order is the positional order: IL:<checkpoint>:<temperature>
        checkpoint: str = ""
        temperature: float = 0.0

    def __init__(self, color, params=None):
        super().__init__(color, params)
        if not self.params.checkpoint:
            raise ValueError("ModelPlayer needs a checkpoint, e.g. IL:runs/<run>/best.pt")
        self.fallbacks = 0  # decisions where the model's choice wasn't playable (should stay 0)

    def decide(self, game, playable_actions):
        import torch

        playable_actions = list(playable_actions)
        if len(playable_actions) == 1:
            return playable_actions[0]
        model = _model(self.params.checkpoint)
        mask = legal_mask_for_game(game, self.color)
        x = torch.as_tensor(v1.features(game, self.color), dtype=torch.float32)[None]
        with torch.no_grad():
            logits = model(x)["logits"][0].numpy().astype(np.float64)
        legal = np.flatnonzero(mask)
        scores = logits[legal]
        if self.params.temperature <= 0:
            index = legal[int(np.argmax(scores))]
        else:
            p = np.exp((scores - scores.max()) / self.params.temperature)
            index = legal[np.random.choice(len(legal), p=p / p.sum())]
        action = decode_action(int(index), game, self.color)
        if action not in playable_actions:
            self.fallbacks += 1
            return playable_actions[0]
        return action


if REGISTRY_KEY not in REGISTRY:
    REGISTRY.register(REGISTRY_KEY, ModelPlayer)
