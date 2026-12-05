"""Tests for the RL track: the environment, starting PPO from an imitation model, the PPO player."""

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("sb3_contrib")

from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from catangrip.encoding import v1  # noqa: E402
from catangrip.evaluation.harness import evaluate  # noqa: E402
from catangrip.imitation.model import load_checkpoint  # noqa: E402
from catangrip.rl.env import AGENT_COLOR, CatanEnv, checkpoint_stats  # noqa: E402
from catangrip.rl.ppo import copy_imitation_weights, new_ppo, set_actor_trainable  # noqa: E402
from conftest import tiny_checkpoint  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
# An MLP imitation checkpoint with random weights, at the layer sizes PPO's MlpPolicy uses.
PUBLISHED = Path(tempfile.mkdtemp()) / "mlp.pt"
tiny_checkpoint(PUBLISHED, hidden_size=256)


def test_env_plays_full_games_with_legal_moves():
    env = CatanEnv(("R", "R", "R"), reward="vp")
    rng = np.random.default_rng(0)
    for episode in range(3):
        obs, _ = env.reset(seed=episode)
        done, total = False, 0.0
        while not done:
            assert obs.shape == (v1.NUM_FEATURES,) and np.isfinite(obs).all()
            assert env.game.state.current_color() == AGENT_COLOR
            mask = env.action_masks()
            assert mask.any()
            obs, reward, terminated, truncated, info = env.step(rng.choice(np.flatnonzero(mask)))
            total += reward
            done = terminated or truncated
        # The VP rewards add up to the final VPs; the win/loss reward is +-1 on top.
        assert np.isclose(total, 0.1 * info["final_vps"] + (1 if info["won"] else -1))


def test_ppo_started_from_imitation_plays_the_imitation_policy():
    stats = checkpoint_stats(PUBLISHED)
    env = CatanEnv(("R", "R", "R"), stats=stats)
    model = new_ppo(DummyVecEnv([lambda: env]), n_steps=64, batch_size=64, device="cpu")
    copy_imitation_weights(model, PUBLISHED)
    imitation, _ = load_checkpoint(PUBLISHED)
    obs, _ = env.reset(seed=1)
    for _ in range(30):
        mask = env.action_masks()
        raw = torch.as_tensor(v1.features(env.game, AGENT_COLOR), dtype=torch.float32)[None]
        with torch.no_grad():
            expected = imitation(raw)["logits"][0].numpy()
            actual = model.policy.get_distribution(torch.as_tensor(obs)[None]).distribution.logits[0].numpy()
        # Same logits up to softmax shift, so the same legal argmax.
        legal = np.flatnonzero(mask)
        assert legal[np.argmax(actual[legal])] == legal[np.argmax(expected[legal])]
        obs, _, terminated, truncated, _ = env.step(legal[np.argmax(expected[legal])])
        if terminated or truncated:
            break


def test_anchor_starts_at_zero_kl_and_survives_save_load(tmp_path):
    from sb3_contrib import MaskablePPO

    stats = checkpoint_stats(PUBLISHED)
    env = CatanEnv(("R", "R", "R"), stats=stats)
    model = new_ppo(DummyVecEnv([lambda: env]), anchored=True, ent_coef=0.1, n_steps=64, batch_size=64, device="cpu")
    copy_imitation_weights(model, PUBLISHED)
    obs, masks = [], []
    o, _ = env.reset(seed=2)
    for _ in range(20):
        m = env.action_masks()
        obs.append(o)
        masks.append(m)
        o, _, terminated, truncated, _ = env.step(int(np.flatnonzero(m)[0]))
        if terminated or truncated:
            o, _ = env.reset()
    obs_t = torch.as_tensor(np.stack(obs))
    masks_t = torch.as_tensor(np.stack(masks))
    actions = torch.as_tensor([int(np.flatnonzero(m)[0]) for m in masks])
    with torch.no_grad():
        _, _, negative_kl = model.policy.evaluate_actions(obs_t, actions, masks_t)
    assert torch.allclose(negative_kl, torch.zeros_like(negative_kl), atol=1e-4), "actor starts as the anchor"

    model.save(tmp_path / "model.zip")
    loaded = MaskablePPO.load(tmp_path / "model.zip", device="cpu")
    for a, b in zip(model.policy.anchor.parameters(), loaded.policy.anchor.parameters()):
        assert torch.equal(a, b) and not b.requires_grad


def test_production_shaping_cancels_out_over_a_game():
    stats = checkpoint_stats(PUBLISHED)
    plain = CatanEnv(("R", "R", "R"), reward="vp", stats=stats)
    shaped = CatanEnv(("R", "R", "R"), reward="vp", stats=stats, production_reward=0.5)
    runs = []
    for env in (plain, shaped):
        env.reset(seed=4)
        start = env.potential if env is shaped else 0.0
        actions = np.random.default_rng(0)
        done, rewards = False, []
        while not done:
            mask = env.action_masks()
            _, reward, terminated, truncated, _ = env.step(actions.choice(np.flatnonzero(mask)))
            rewards.append(reward)
            done = terminated or truncated
        runs.append((np.array(rewards), start))
    (plain_rewards, _), (shaped_rewards, start) = runs
    # Same seed and same moves, so the same game. Shaping changes individual rewards...
    assert len(plain_rewards) == len(shaped_rewards)
    assert not np.allclose(plain_rewards, shaped_rewards)
    # ...but over the whole game it only adds -0.5 * (production when the agent first moved).
    assert np.isclose(shaped_rewards.sum(), plain_rewards.sum() - 0.5 * start)


def test_opponent_mix_draws_every_table():
    env = CatanEnv([(("R", "R", "R"), 0.5), (("W", "W", "R"), 0.5)], stats=checkpoint_stats(PUBLISHED))
    tables = set()
    for seed in range(20):
        env.reset(seed=seed)
        tables.add(env.opponents)
    assert tables == {("R", "R", "R"), ("W", "W", "R")}


def test_actor_freeze_leaves_critic_trainable():
    env = CatanEnv(("R", "R", "R"), stats=checkpoint_stats(PUBLISHED))
    model = new_ppo(DummyVecEnv([lambda: env]), n_steps=64, batch_size=64, device="cpu")
    set_actor_trainable(model, False)
    actor = [p.requires_grad for p in model.policy.action_net.parameters()]
    critic = [p.requires_grad for p in model.policy.value_net.parameters()]
    assert not any(actor) and all(critic)


def test_ppo_player_runs_in_the_harness(tmp_path):
    stats = checkpoint_stats(PUBLISHED)
    model = new_ppo(DummyVecEnv([lambda: CatanEnv(("R", "R", "R"), stats=stats)]), n_steps=64, batch_size=64)
    copy_imitation_weights(model, PUBLISHED)
    model.save(tmp_path / "model.zip")
    np.savez(tmp_path / "stats.npz", mean=stats[0], std=stats[1])
    # Relative path: a Windows drive letter's colon would split the "PPO:<path>" spec.
    spec = "PPO:" + os.path.relpath(tmp_path / "model.zip").replace("\\", "/")
    games, summary = evaluate(spec, "R", num_games=2, seed=0)
    assert summary["games"] == 2 and all(g["status"] == "finished" for g in games)


GNN = REPO_ROOT / "models/gnn_imitation/best.pt"
needs_gnn = pytest.mark.skipif(not GNN.exists(), reason="GNN checkpoint not present")


def test_raw_observations_are_the_v1_features():
    env = CatanEnv(("R", "R", "R"), raw_observations=True)
    obs, _ = env.reset(seed=3)
    assert np.allclose(obs, v1.features(env.game, AGENT_COLOR).astype(np.float32))


def _gnn_ppo(env, kl_anchor):
    from catangrip.rl.net_policy import ImitationNetPolicy, network_spec
    from sb3_contrib import MaskablePPO

    return MaskablePPO(ImitationNetPolicy, DummyVecEnv([lambda: env]), n_steps=64, batch_size=64, ent_coef=0.03,
                       policy_kwargs={"spec": network_spec(GNN), "kl_anchor": kl_anchor}, device="cpu")


@needs_gnn
def test_gnn_ppo_starts_as_the_gnn_with_zero_kl():
    env = CatanEnv(("R", "R", "R"), raw_observations=True)
    model = _gnn_ppo(env, kl_anchor=True)
    gnn, _ = load_checkpoint(GNN)
    obs, masks = [], []
    o, _ = env.reset(seed=5)
    for _ in range(12):
        m = env.action_masks()
        obs.append(o)
        masks.append(m)
        o, _, terminated, truncated, _ = env.step(int(np.flatnonzero(m)[0]))
        if terminated or truncated:
            o, _ = env.reset()
    x = torch.as_tensor(np.stack(obs))
    mask = torch.as_tensor(np.stack(masks))
    with torch.no_grad():
        expected = gnn(x)
        distribution = model.policy.get_distribution(x, mask.numpy())
        values = model.policy.predict_values(x)
        actions = torch.as_tensor([int(np.flatnonzero(m)[0]) for m in masks])
        _, _, negative_kl = model.policy.evaluate_actions(x, actions, mask)
    legal = mask.numpy()
    ours = distribution.distribution.logits.numpy()
    theirs = expected["logits"].numpy()
    for row in range(len(obs)):
        idx = np.flatnonzero(legal[row])
        assert idx[np.argmax(ours[row, idx])] == idx[np.argmax(theirs[row, idx])]
    assert torch.allclose(values.squeeze(-1), 2 * torch.sigmoid(expected["value"]) - 1, atol=1e-5)
    assert torch.allclose(negative_kl, torch.zeros_like(negative_kl), atol=1e-4)


@needs_gnn
def test_gnn_ppo_exports_a_checkpoint_that_il_and_la_play(tmp_path):
    from catangrip.rl.net_policy import save_imitation_checkpoint

    env = CatanEnv(("R", "R", "R"), raw_observations=True)
    model = _gnn_ppo(env, kl_anchor=False)
    model.policy.set_actor_trainable(False)
    trainable = {n for n, p in model.policy.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith(("net.value.", "value_scale", "value_offset")) for n in trainable)
    model.policy.set_actor_trainable(True)

    path = tmp_path / "policy.pt"
    save_imitation_checkpoint(model, path)
    exported, checkpoint = load_checkpoint(path)
    gnn, _ = load_checkpoint(GNN)
    for (k, a), (_, b) in zip(exported.state_dict().items(), gnn.state_dict().items()):
        assert torch.equal(a, b), k
    assert checkpoint["config"]["architecture"] == "gnn"
    spec = os.path.relpath(path).replace("\\", "/")
    for candidate in (f"IL:{spec}", f"LA:{spec}:0.25"):
        games, summary = evaluate(candidate, "R", num_games=1, seed=0)
        assert summary["games"] == 1 and games[0]["status"] == "finished"


def test_our_own_model_can_sit_at_a_training_table():
    # "F,F,IL:<checkpoint>" tables (round 2's self-play opponents): the env registers IL: itself.
    spec = "IL:" + os.path.relpath(PUBLISHED).replace("\\", "/")
    env = CatanEnv(("R", "R", spec), reward="vp", raw_observations=True)
    obs, _ = env.reset(seed=0)
    assert any(type(p).__name__ == "ModelPlayer" for p in env.game.state.players)
    rng = np.random.default_rng(0)
    done = False
    while not done:
        obs, _, terminated, truncated, info = env.step(rng.choice(np.flatnonzero(env.action_masks())))
        done = terminated or truncated
    assert info["table"] == "RR" + spec
