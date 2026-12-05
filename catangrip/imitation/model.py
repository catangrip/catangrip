"""Deepro's shared policy/value model, losses, weighting, and inference."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from catangrip.encoding.actions import (  # noqa: F401  decode/legal mask re-exported
    ACTION_ENCODING,
    ACTIONS,
    decode_action,
    legal_mask_for_game,
)


class PolicyValueNet(nn.Module):
    def __init__(self, mean, std, hidden_size=256, value_target="win", auxiliary=False,
                 num_layers=2):
        """num_layers hidden ReLU layers of hidden_size units, shared by the heads.

        The layers sit at encoder.0, encoder.2, ... so a 2-layer network keeps the parameter
        names of checkpoints saved before num_layers existed.
        """
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1.")
        self.register_buffer("feature_mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("feature_std", torch.tensor(std, dtype=torch.float32))
        self.value_target = value_target
        layers, width = [], len(mean)
        for _ in range(num_layers):
            layers += [nn.Linear(width, hidden_size), nn.ReLU()]
            width = hidden_size
        self.encoder = nn.Sequential(*layers)
        self.policy = nn.Linear(hidden_size, len(ACTIONS))
        self.value = nn.Linear(hidden_size, 1)
        self.points = nn.Linear(hidden_size, 1) if auxiliary else None

    def forward(self, x):
        encoded = self.encoder((x - self.feature_mean) / self.feature_std)
        raw_value = self.value(encoded).squeeze(-1)
        return {
            "logits": self.policy(encoded),
            "value": raw_value if self.value_target == "win" else raw_value.tanh(),
            "points": self.points(encoded).squeeze(-1) if self.points is not None else None,
        }

    def win_probability(self, value):
        return value.sigmoid() if self.value_target == "win" else (value + 1) / 2


def policy_weights(strategy, batch, stats, baseline=None, beta=1.0, cap=10.0):
    """Weights are detached, capped, then normalized by their sum in the loss."""
    device = batch["x"].device
    weights = torch.ones(len(batch["x"]), device=device)
    mask = batch["policy_ok"]
    if not mask.any():
        return weights
    if strategy == "teacher_balanced":
        counts = stats["teacher_counts"]
        total = sum(counts.values())
        values = [total / (len(counts) * counts[b]) if ok else 1.0
                  for b, ok in zip(batch["bots"], mask.cpu().tolist())]
        weights = torch.tensor(values, device=device)
    elif strategy == "action_balanced":
        counts = torch.tensor(stats["action_counts"], device=device, dtype=torch.float32)
        table = counts.clamp_min(1).rsqrt()
        table /= (table * counts).sum() / counts.sum()
        weights = table[batch["actions"]]
    elif strategy == "outcome_weighted":
        weights = torch.where(batch["returns"] > 0, 2.0, 1.0)
    elif strategy == "advantage_weighted":
        if baseline is None:
            raise ValueError("Advantage weighting requires the frozen warm-up value baseline.")
        with torch.no_grad():
            predicted = baseline(batch["x"])["value"]
            signed_value = 2 * baseline.win_probability(predicted) - 1
            advantage = batch["returns"] - signed_value
            weights = torch.exp(torch.clamp(advantage / beta, min=-20.0, max=float(np.log(cap))))
    elif strategy != "bc":
        raise ValueError(f"Unknown policy strategy: {strategy}")
    return weights.detach().clamp(max=cap)


def objectives(output, batch, weights, value_target, auxiliary_weight=0.0, policy_enabled=True):
    mask = batch["policy_ok"]
    if policy_enabled and mask.any():
        per_row = F.cross_entropy(output["logits"][mask], batch["actions"][mask], reduction="none")
        policy_loss = (per_row * weights[mask]).sum() / weights[mask].sum()
    else:
        policy_loss = output["logits"].sum() * 0
    if value_target == "win":
        value_loss = F.binary_cross_entropy_with_logits(
            output["value"], (batch["returns"] + 1) / 2
        )
    else:
        value_loss = F.mse_loss(output["value"], batch["returns"])
    auxiliary_loss = (
        F.mse_loss(output["points"], batch["points"])
        if auxiliary_weight > 0 else output["value"].sum() * 0
    )
    total = policy_loss + value_loss + auxiliary_weight * auxiliary_loss
    return total, dict(policy=policy_loss, value=value_loss, auxiliary=auxiliary_loss)


def tensor_batch(batch, device):
    result = dict(batch)
    for key in ("x", "returns", "points"):
        result[key] = torch.as_tensor(batch[key], dtype=torch.float32, device=device)
    result["actions"] = torch.as_tensor(batch["actions"], dtype=torch.long, device=device)
    result["policy_ok"] = torch.as_tensor(batch["policy_ok"], dtype=torch.bool, device=device)
    return result


def build_model(config, stats, feature_columns):
    """The network a config describes: "mlp" (PolicyValueNet) or "gnn" (GraphPolicyValueNet).

    Checkpoints from before these options are 2-layer MLPs.
    """
    architecture = config.get("architecture", "mlp")
    if architecture == "mlp":
        return PolicyValueNet(
            stats["mean"], stats["std"], config["hidden_size"],
            config["value_target"], config["auxiliary_weight"] > 0,
            num_layers=config.get("num_layers", 2),
        )
    if architecture == "gnn":
        from .gnn import GraphPolicyValueNet

        return GraphPolicyValueNet(
            stats["mean"], stats["std"], feature_columns, config["hidden_size"],
            config["value_target"], config["auxiliary_weight"] > 0,
            num_layers=config["num_layers"],
        )
    if architecture in ("cnn", "mlp_production"):
        from .cnn import BoardCNNPolicyValueNet, ProductionMLP

        network = BoardCNNPolicyValueNet if architecture == "cnn" else ProductionMLP
        return network(
            stats["mean"], stats["std"], feature_columns, config["hidden_size"],
            config["value_target"], config["auxiliary_weight"] > 0,
            num_layers=config["num_layers"],
        )
    raise ValueError(f"Unknown architecture: {architecture}")


def load_checkpoint(path, device="cpu"):
    """Load a checkpoint made by this trainer using PyTorch's restricted loader."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("action_encoding") != ACTION_ENCODING:
        raise ValueError("Unsupported checkpoint action encoding.")
    if checkpoint.get("action_vocabulary") != [repr(a) for a in ACTIONS]:
        raise ValueError("Catanatron action vocabulary differs from the checkpoint.")
    model = build_model(checkpoint["config"], checkpoint["statistics"], checkpoint["feature_columns"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


@torch.inference_mode()
def predict(model, features, legal_mask):
    """Predict from raw feature values in saved order and a RELATIVE action mask.

    This helper requires at least one legal action and never returns an illegal
    action with nonzero probability. It accepts one observation at a time.
    """
    device = next(model.parameters()).device
    x = torch.as_tensor(features, dtype=torch.float32, device=device)
    mask = torch.as_tensor(legal_mask, dtype=torch.bool, device=device)
    if x.shape != model.feature_mean.shape or not torch.isfinite(x).all():
        raise ValueError("Expected one finite feature vector in checkpoint feature order.")
    if mask.shape != (len(ACTIONS),) or not mask.any():
        raise ValueError("Expected a relative legal-action mask with at least one legal action.")
    output = model(x.unsqueeze(0))
    probabilities = output["logits"][0].masked_fill(~mask, -torch.inf).softmax(-1)
    return probabilities.cpu().numpy(), float(model.win_probability(output["value"])[0])
