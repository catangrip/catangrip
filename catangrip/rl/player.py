"""A Catanatron player that plays a trained PPO policy, registered as "PPO".

Use it like any bot code in the evaluation harness:
    python scripts/evaluate/evaluate.py --candidates PPO:runs/rl/<run>/model.zip --opponents R F --games 200

The model folder must also hold stats.npz (the observation mean and std the run was trained
with), which scripts/train/train_ppo.py writes next to model.zip.

On Windows, give the path relative to the repo root: a drive letter's colon ("C:\\...") would
split the spec, since ":" separates parameters.

Each decision: the v1 features from this player's view, normalized like in training, the legal
mask from catangrip.encoding.actions, and the policy's most likely legal move (greedy).
"""

import dataclasses
from pathlib import Path

import numpy as np
from catanatron.models.player import Player
from catanatron.players import REGISTRY

from catangrip.encoding import v1
from catangrip.encoding.actions import decode_action, legal_mask_for_game

REGISTRY_KEY = "PPO"

_POLICIES = {}  # model path -> (policy, mean, std), so each worker process loads a model once


def _policy(path):
    if path not in _POLICIES:
        import torch  # imported here so registering the player doesn't load torch
        from sb3_contrib import MaskablePPO

        torch.set_num_threads(1)  # games run in parallel processes; one thread each
        stats = np.load(Path(path).with_name("stats.npz"))
        policy = MaskablePPO.load(path, device="cpu").policy
        _POLICIES[path] = (policy, stats["mean"], stats["std"])
    return _POLICIES[path]


class PPOPlayer(Player):
    """Plays the legal move a trained PPO policy finds most likely."""

    LABEL = "PPO model"

    @dataclasses.dataclass(frozen=True)
    class Params:
        model: str = ""

    def __init__(self, color, params=None):
        super().__init__(color, params)
        if not self.params.model:
            raise ValueError("PPOPlayer needs a model, e.g. PPO:runs/rl/<run>/model.zip")

    def decide(self, game, playable_actions):
        playable_actions = list(playable_actions)
        if len(playable_actions) == 1:
            return playable_actions[0]
        policy, mean, std = _policy(self.params.model)
        obs = ((v1.features(game, self.color) - mean) / std).astype(np.float32)
        mask = legal_mask_for_game(game, self.color)
        index, _ = policy.predict(obs, action_masks=mask, deterministic=True)
        return decode_action(int(index), game, self.color)


if REGISTRY_KEY not in REGISTRY:
    REGISTRY.register(REGISTRY_KEY, PPOPlayer)
