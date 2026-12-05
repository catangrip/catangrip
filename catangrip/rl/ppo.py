"""PPO (sb3-contrib MaskablePPO) set up to match our imitation models, so it can start from one.

    model = new_ppo(env, hidden_size=256, anchored=True, ent_coef=0.1)   # ent_coef = KL strength
    copy_imitation_weights(model, "runs/<your MLP imitation run>/best.pt")
    set_actor_trainable(model, False)    # e.g. to warm up the critic first

The PPO network is the imitation network's shape: features -> Linear(256) -> ReLU ->
Linear(256) -> ReLU -> 370 move logits (the actor), plus a separate critic of the same shape
ending in one number (the expected return). The environment (catangrip.rl.env) normalizes
observations with the imitation checkpoint's mean and std, so after copy_imitation_weights the
actor computes exactly the imitation policy's logits.
"""

import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from torch import nn


class AnchoredPolicy(MaskableActorCriticPolicy):
    """MaskablePPO's policy, plus a frozen copy of the imitation policy (the "anchor").

    PPO's loss is policy_loss + ent_coef * entropy_loss + vf_coef * value_loss, where
    entropy_loss = -mean(entropy from evaluate_actions). This policy reports -KL(anchor || current)
    in place of the entropy, so the loss becomes policy_loss + ent_coef * KL + vf_coef * value_loss:
    ent_coef is now the strength of the pull back toward the imitation policy, and there is
    no entropy bonus. The KL is over the legal moves only.

    Why: starting from imitation, plain PPO first drifts away from the imitation policy and gets
    worse (docs/reinforcement_learning.md). The anchor lets it change only where the reward keeps pointing.
    """

    def __init__(self, *args, anchor_hidden=256, **kwargs):
        super().__init__(*args, **kwargs)
        n_in, n_out = self.observation_space.shape[0], self.action_space.n
        self.anchor = nn.Sequential(
            nn.Linear(n_in, anchor_hidden), nn.ReLU(),
            nn.Linear(anchor_hidden, anchor_hidden), nn.ReLU(),
            nn.Linear(anchor_hidden, n_out),
        )
        self.anchor.requires_grad_(False)  # not in the optimizer either: it's built in super().__init__

    def evaluate_actions(self, obs, actions, action_masks=None):
        # Same as MaskableActorCriticPolicy.evaluate_actions, except for the returned "entropy".
        features = self.extract_features(obs)
        if self.share_features_extractor:
            latent_pi, latent_vf = self.mlp_extractor(features)
        else:
            pi_features, vf_features = features
            latent_pi = self.mlp_extractor.forward_actor(pi_features)
            latent_vf = self.mlp_extractor.forward_critic(vf_features)
        distribution = self._get_action_dist_from_latent(latent_pi)
        if action_masks is not None:
            distribution.apply_masking(action_masks)
        log_prob = distribution.log_prob(actions)
        values = self.value_net(latent_vf)

        log_current = distribution.distribution.logits  # log-probabilities, illegal moves ~ -inf
        with torch.no_grad():
            anchor_logits = self.anchor(obs)
            if action_masks is not None:
                legal = torch.as_tensor(action_masks, device=obs.device).reshape(anchor_logits.shape).bool()
                anchor_logits = anchor_logits.masked_fill(~legal, -1e8)
            log_anchor = torch.log_softmax(anchor_logits, dim=-1)
        kl = (log_anchor.exp() * (log_anchor - log_current)).sum(dim=-1)
        return values, log_prob, -kl


def new_ppo(env, hidden_size=256, anchored=False, **ppo_kwargs):
    """MaskablePPO with the imitation model's layer sizes. anchored=True uses AnchoredPolicy."""
    policy_kwargs = {"net_arch": [hidden_size, hidden_size], "activation_fn": torch.nn.ReLU}
    if anchored:
        policy_kwargs["anchor_hidden"] = hidden_size
    return MaskablePPO(AnchoredPolicy if anchored else "MlpPolicy", env, policy_kwargs=policy_kwargs, **ppo_kwargs)


def _linears(module):
    return [m for m in module.modules() if isinstance(m, torch.nn.Linear)]


def copy_imitation_weights(model, checkpoint_path):
    """Copy an imitation checkpoint (catangrip.imitation.model) into the PPO networks.

    Actor: the imitation encoder and policy head, so PPO starts as the imitation policy.
    Critic: the encoder too (its features already describe positions), with a fresh last layer:
    the imitation value head predicts a win probability, not PPO's discounted return.
    """
    from catangrip.imitation.model import load_checkpoint

    imitation, _ = load_checkpoint(checkpoint_path)
    source = _linears(imitation.encoder)
    policy = model.policy
    for target_net in (policy.mlp_extractor.policy_net, policy.mlp_extractor.value_net):
        targets = _linears(target_net)
        if [t.weight.shape for t in targets] != [s.weight.shape for s in source]:
            raise ValueError("The PPO network and the imitation encoder have different layer sizes")
        with torch.no_grad():
            for s, t in zip(source, targets):
                t.weight.copy_(s.weight)
                t.bias.copy_(s.bias)
    with torch.no_grad():
        policy.action_net.weight.copy_(imitation.policy.weight)
        policy.action_net.bias.copy_(imitation.policy.bias)
        if isinstance(policy, AnchoredPolicy):  # the anchor is the imitation policy, frozen
            for s, t in zip(source + [imitation.policy], _linears(policy.anchor)):
                t.weight.copy_(s.weight)
                t.bias.copy_(s.bias)


def set_actor_trainable(model, trainable):
    """Freeze (False) or unfreeze (True) the actor; the critic always trains."""
    for module in (model.policy.mlp_extractor.policy_net, model.policy.action_net):
        for p in module.parameters():
            p.requires_grad_(trainable)
