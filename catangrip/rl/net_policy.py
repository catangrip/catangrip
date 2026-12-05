"""PPO directly on one of our imitation networks (GNN, CNN or MLP), for sb3-contrib MaskablePPO.

    spec = network_spec("models/gnn_imitation/best.pt")
    model = MaskablePPO(ImitationNetPolicy, env, policy_kwargs={"spec": spec, "kl_anchor": True}, ...)
    save_imitation_checkpoint(model, "runs/rl/<run>/policy.pt")   # plays as IL:/LA:

The policy *is* the imitation network, built with catangrip.imitation.model.build_model,
so any architecture the imitation trainer makes works:
- actor: the network's 370 move logits, masked to the legal moves;
- critic: a learned scale and offset on the network's own value output (a win logit), so the
  critic starts from the imitation value, not from random weights. Actor and critic share the
  network, as in the imitation model;
- optional anchor: a frozen copy of the starting network. As in catangrip.rl.ppo.AnchoredPolicy,
  evaluate_actions() reports -KL(anchor || current) over the legal moves in place of the
  entropy, so PPO's ent_coef becomes the strength of the pull back toward the imitation policy.

Observations must be the raw v1 features (CatanEnv(raw_observations=True)): these networks
normalize their inputs themselves. The fine-tuned network is saved in the imitation checkpoint
format, so IL:, LA: and TS: play it unchanged (search on top of the RL policy).
"""

import copy

import torch
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from torch import nn

from catangrip.encoding import v1
from catangrip.imitation.model import build_model

# Checkpoint keys carried over unchanged to the fine-tuned network's checkpoint.
_KEPT_KEYS = ("config", "statistics", "feature_columns", "action_encoding", "action_vocabulary")


def network_spec(checkpoint_path):
    """What's needed to rebuild an imitation network, plus its trained weights.

    Stored in the PPO model's policy_kwargs, so a saved PPO model.zip is self-contained.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if tuple(checkpoint["feature_columns"]) != v1.COLUMNS:
        raise ValueError(f"{checkpoint_path} was trained on different features than catangrip.encoding.v1")
    if checkpoint["config"].get("value_target", "win") != "win":
        raise ValueError("The critic is built on a win-logit value head (value_target 'win')")
    spec = {k: checkpoint[k] for k in _KEPT_KEYS}
    spec["model"] = checkpoint["model"]
    spec["source"] = str(checkpoint_path)
    return spec


class ImitationNetPolicy(MaskableActorCriticPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, spec=None, kl_anchor=False, **kwargs):
        if spec is None:
            raise ValueError("ImitationNetPolicy needs spec=network_spec(<imitation checkpoint>)")
        self.spec = spec
        self.kl_anchor = kl_anchor
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    def _build(self, lr_schedule):
        # Replaces sb3's MLP extractor, action net and value net with the imitation network.
        self.net = build_model(self.spec["config"], self.spec["statistics"], self.spec["feature_columns"])
        self.net.load_state_dict(self.spec["model"])
        # Critic = scale * (2 sigmoid(win logit) - 1) + offset: about the expected +-1 game outcome.
        self.value_scale = nn.Parameter(torch.ones(1))
        self.value_offset = nn.Parameter(torch.zeros(1))
        self.anchor = None
        if self.kl_anchor:
            self.anchor = copy.deepcopy(self.net)
            self.anchor.requires_grad_(False)
        self.optimizer = self.optimizer_class(
            [p for p in self.parameters() if p.requires_grad], lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_constructor_parameters(self):
        data = super()._get_constructor_parameters()
        data.update(spec=self.spec, kl_anchor=self.kl_anchor)
        return data

    def _outputs(self, obs):
        out = self.net(obs.float())
        values = self.value_scale * (2 * torch.sigmoid(out["value"]) - 1) + self.value_offset
        return out["logits"], values.reshape(-1, 1)

    def _distribution(self, logits, action_masks):
        distribution = self.action_dist.proba_distribution(action_logits=logits)
        if action_masks is not None:
            distribution.apply_masking(action_masks)
        return distribution

    def forward(self, obs, deterministic=False, action_masks=None):
        logits, values = self._outputs(obs)
        distribution = self._distribution(logits, action_masks)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        return actions.reshape((-1, *self.action_space.shape)), values, log_prob

    def get_distribution(self, obs, action_masks=None):
        return self._distribution(self.net(obs.float())["logits"], action_masks)

    def predict_values(self, obs):
        return self._outputs(obs)[1]

    def evaluate_actions(self, obs, actions, action_masks=None):
        logits, values = self._outputs(obs)
        distribution = self._distribution(logits, action_masks)
        log_prob = distribution.log_prob(actions)
        if self.anchor is None:
            return values, log_prob, distribution.entropy()
        # -KL(anchor || current) over the legal moves, so that ent_coef * entropy_loss is
        # ent_coef * KL (see catangrip.rl.ppo.AnchoredPolicy).
        log_current = distribution.distribution.logits
        with torch.no_grad():
            anchor_logits = self.anchor(obs.float())["logits"]
            if action_masks is not None:
                legal = torch.as_tensor(action_masks, device=obs.device).reshape(anchor_logits.shape).bool()
                anchor_logits = anchor_logits.masked_fill(~legal, -1e8)
            log_anchor = torch.log_softmax(anchor_logits, dim=-1)
        kl = (log_anchor.exp() * (log_anchor - log_current)).sum(dim=-1)
        return values, log_prob, -kl

    def set_actor_trainable(self, trainable):
        """Freeze (False) everything but the critic: the value head and its scale and offset."""
        value_head = set(id(p) for p in self.net.value.parameters())
        for p in self.net.parameters():
            if id(p) not in value_head:
                p.requires_grad_(trainable)


def save_imitation_checkpoint(model, path, info=None):
    """Write the fine-tuned network in the imitation trainer's checkpoint format.

    load_checkpoint() (and so IL:, LA:, TS:) loads it like any imitation checkpoint. Its value
    head is the one PPO trained as the critic; LA's optional separate value checkpoint can pair
    the fine-tuned policy with another value.
    """
    policy = model.policy
    checkpoint = {k: policy.spec[k] for k in _KEPT_KEYS}
    checkpoint["model"] = {k: v.detach().cpu() for k, v in policy.net.state_dict().items()}
    checkpoint["ppo"] = {"init": policy.spec["source"], "timesteps": int(model.num_timesteps), **(info or {})}
    torch.save(checkpoint, path)
