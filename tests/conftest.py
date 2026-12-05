"""Shared test helpers. pytest puts this folder on sys.path, so tests can `from conftest import ...`."""

import torch

from catangrip.encoding import v1
from catangrip.encoding.actions import ACTION_ENCODING, ACTIONS
from catangrip.imitation.model import PolicyValueNet


def tiny_checkpoint(path, feature_columns=v1.COLUMNS, hidden_size=8):
    """A checkpoint in the format scripts/train/train_imitation.py writes, with random weights."""
    n = len(feature_columns)
    model = PolicyValueNet([0.0] * n, [1.0] * n, hidden_size=hidden_size)
    torch.save({
        "model": model.state_dict(),
        "config": {"hidden_size": hidden_size, "value_target": "win", "auxiliary_weight": 0.0},
        "statistics": {"mean": [0.0] * n, "std": [1.0] * n},
        "feature_columns": list(feature_columns),
        "action_encoding": ACTION_ENCODING,
        "action_vocabulary": [repr(a) for a in ACTIONS],
    }, path)
    return path
