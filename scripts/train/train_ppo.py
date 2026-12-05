"""Train a PPO agent (sb3-contrib MaskablePPO) in 4-player Catan against three bots.

Usage:
    # from scratch, against random bots
    python scripts/train/train_ppo.py --run scratch_vsR --opponents R R R --reward vp --steps 300000
    # starting from an imitation model
    python scripts/train/train_ppo.py --run il_vsR --opponents R R R --reward vp --steps 300000 \
        --init runs/<your MLP imitation run>/best.pt
    # from an imitation model against F, warming up the critic first, with small, careful updates
    python scripts/train/train_ppo.py --run il_vsF_careful --opponents F F F --reward vp --steps 200000 \
        --init <checkpoint> --critic-warmup 30000 --lr 3e-5 --ent-coef 0 --clip 0.1
    # then score it with the shared harness:
    python scripts/evaluate/evaluate.py --candidates PPO:runs/rl/il_vsF_careful/model.zip --opponents R F --games 200

INPUT
    No dataset. Games are simulated on the fly by catangrip.rl.env.CatanEnv: our agent against
    three Catanatron bots (--opponents). Optionally an imitation checkpoint (--init) whose
    weights the PPO actor starts from. Observations are normalized with --stats (default: the
    published action_balanced checkpoint's feature mean and std, which any --init also uses).

OUTPUT, in runs/rl/<run>/:
    model.zip      the trained policy; play it with the "PPO:<path>" bot code
    stats.npz      the observation mean and std, which the PPO player needs next to model.zip
    progress.csv   one line per finished training game: steps so far, won, final VPs, and the
                   win rate and mean VPs over the last 100 games
    config.json    the arguments used
    checkpoint_<steps>_steps.zip   snapshots along the way

--critic-warmup N trains only the critic (value network) for the first N steps, with the actor
frozen. With --init, the actor already plays well but the critic starts from scratch; without
a warm-up, PPO's first updates follow a critic that's still guessing, which can undo what the
actor learned by imitation.

GNN AND CNN STARTING POINTS
    With --init pointing at a GNN or CNN imitation checkpoint (or with --net-policy for an
    MLP one), PPO trains that network itself (catangrip/rl/net_policy.py) on raw v1 features,
    and also writes it in the imitation checkpoint format, which IL:, LA: and TS: play:
        policy.pt                 the final network
        policy_<steps>.pt         snapshots every --save-every steps
    e.g. python scripts/train/train_ppo.py --run gnn_ppo --init models/gnn_imitation/best.pt \
             --opponent-mix "F,F,F=0.6" "F,F,AB=0.25" "F,F,W=0.15" --kl-coef 0.03 \
             --production-reward 1.0 --critic-warmup 30000 --lr 1e-4 --envs 48 --device cuda
         python scripts/evaluate/evaluate.py --candidates IL:runs/rl/gnn_ppo/policy.pt \
             LA:runs/rl/gnn_ppo/policy.pt:0.25 --opponents F --games 400

RESUMING (e.g. on AWS, with --out "{checkpoints}/<run>")
    latest.zip is saved every --save-every steps. --resume continues from it, up to --steps
    in total, instead of starting over.
"""

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from sb3_contrib import MaskablePPO

from catangrip.rl.env import DEFAULT_STATS_CHECKPOINT, CatanEnv, checkpoint_stats, parse_opponent_mix
from catangrip.rl.net_policy import ImitationNetPolicy, network_spec, save_imitation_checkpoint
from catangrip.rl.ppo import copy_imitation_weights, new_ppo, set_actor_trainable

REPO_ROOT = Path(__file__).resolve().parents[2]


class GameLogger(BaseCallback):
    """Write one line per finished training game to progress.csv."""

    def __init__(self, path):
        super().__init__()
        self.path = path
        self.recent = deque(maxlen=100)
        self.games = 0
        self.start = time.time()

    def _on_training_start(self):
        if not hasattr(self, "file"):
            resuming = self.path.exists() and self.path.stat().st_size > 0
            self.file = open(self.path, "a" if resuming else "w")
            if not resuming:
                self.file.write("timesteps,game,table,won,final_vps,win_rate_100,mean_vps_100\n")

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done and "won" in info:
                self.games += 1
                self.recent.append((info["won"], info["final_vps"]))
                won, vps = zip(*self.recent)
                self.file.write(f"{self.num_timesteps},{self.games},{info['table']},{int(info['won'])},"
                                f"{info['final_vps']},{np.mean(won):.3f},{np.mean(vps):.2f}\n")
                if self.games % 100 == 0:
                    self.file.flush()
                    print(f"  {self.num_timesteps:,} steps, {self.games} games: win rate (last 100) "
                          f"{np.mean(won):.2f}, VP {np.mean(vps):.1f}, "
                          f"{self.num_timesteps / (time.time() - self.start):.0f} steps/s", flush=True)
        return True


class Saver(BaseCallback):
    """Every `every` steps: latest.zip (to resume) and, for a network policy, policy_<steps>.pt."""

    def __init__(self, out, every, logger, export):
        super().__init__()
        self.out, self.every, self.game_logger, self.export = out, every, logger, export
        self.next = None

    def _on_training_start(self):
        self.next = (self.num_timesteps // self.every + 1) * self.every

    def _on_step(self):
        if self.num_timesteps >= self.next:
            self.next += self.every
            self.game_logger.file.flush()
            self.model.save(self.out / "latest.zip")
            if self.export:
                save_imitation_checkpoint(self.model, self.out / f"policy_{self.num_timesteps}.pt")
        return True


def checkpoint_architecture(path):
    return torch.load(path, map_location="cpu", weights_only=True)["config"].get("architecture", "mlp")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", required=True, help="output folder in runs/rl/")
    parser.add_argument("--opponents", nargs=3, default=["R", "R", "R"], help="three bot codes")
    parser.add_argument("--opponent-mix", nargs="+", metavar="TABLE=WEIGHT",
                        help='draw each game\'s table from a mix instead, e.g. "F,F,F=0.6" "F,F,W=0.4"')
    parser.add_argument("--production-reward", type=float, default=0.0,
                        help="potential-based shaping on expected production per roll (catangrip/rl/env.py)")
    parser.add_argument("--kl-coef", type=float, default=0.0,
                        help="pull toward the --init imitation policy (KL penalty); replaces the entropy bonus")
    parser.add_argument("--reward", choices=["win", "vp"], default="vp")
    parser.add_argument("--steps", type=int, default=300_000, help="agent decisions to train on")
    parser.add_argument("--envs", type=int, default=4, help="games simulated in parallel")
    parser.add_argument("--init", type=Path, help="imitation checkpoint to start the actor from")
    parser.add_argument("--stats", type=Path, default=Path(DEFAULT_STATS_CHECKPOINT),
                        help="checkpoint whose feature mean/std normalize observations")
    parser.add_argument("--critic-warmup", type=int, default=0, help="steps training only the critic")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-lr", type=float, default=3e-4, help="learning rate during the critic warm-up")
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--net-policy", action="store_true",
                        help="train the --init network itself (automatic for GNN and CNN checkpoints)")
    parser.add_argument("--device", default="auto", help="where PPO updates run: auto, cpu or cuda")
    parser.add_argument("--n-steps", type=int, default=1024, help="steps per env per PPO update")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--save-every", type=int, default=100_000, help="steps between latest.zip saves")
    parser.add_argument("--out", type=Path, help="output folder (default: runs/rl/<run>)")
    parser.add_argument("--resume", action="store_true", help="continue from <out>/latest.zip if it exists")
    args = parser.parse_args()

    out = args.out or REPO_ROOT / "runs" / "rl" / args.run
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    # One thread: the network is small and the CPU is shared with the game processes.
    # More threads made each prediction ~10x slower on an 8-core laptop.
    torch.set_num_threads(1)

    if args.kl_coef and not args.init:
        parser.error("--kl-coef needs --init: it pulls toward that imitation policy")
    net_policy = args.net_policy or (args.init is not None and checkpoint_architecture(args.init) != "mlp")
    if net_policy and not args.init:
        parser.error("--net-policy needs --init: the imitation network to train")

    opponents = parse_opponent_mix(args.opponent_mix) if args.opponent_mix else tuple(args.opponents)
    reward, production_reward = args.reward, args.production_reward
    if net_policy:
        env_kwargs = {"raw_observations": True}
    else:
        mean, std = checkpoint_stats(args.init or args.stats)
        np.savez(out / "stats.npz", mean=mean, std=std)
        env_kwargs = {"stats": (mean, std)}
    env = SubprocVecEnv([lambda: CatanEnv(opponents, reward, production_reward=production_reward, **env_kwargs)
                         for _ in range(args.envs)])
    env.seed(args.seed)

    ppo_kwargs = dict(
        n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=5,
        learning_rate=args.warmup_lr if args.critic_warmup else args.lr,
        gamma=0.999,  # a game is ~200 of our decisions and the win comes only at the end
        gae_lambda=0.95, clip_range=args.clip,
        # With an anchor, PPO's entropy coefficient is the KL coefficient (catangrip/rl/ppo.py).
        ent_coef=args.kl_coef if args.kl_coef else args.ent_coef,
        seed=args.seed, verbose=0, device=args.device,
    )
    latest = out / "latest.zip"
    if args.resume and latest.exists():
        model = MaskablePPO.load(latest, env=env, device=args.device)
        print(f"Resuming from {latest} at {model.num_timesteps:,} steps")
    elif net_policy:
        model = MaskablePPO(ImitationNetPolicy, env,
                            policy_kwargs={"spec": network_spec(args.init), "kl_anchor": args.kl_coef > 0},
                            **ppo_kwargs)
        print(f"Training the {checkpoint_architecture(args.init)} network from {args.init} on {model.device}")
    else:
        model = new_ppo(env, hidden_size=args.hidden, anchored=args.kl_coef > 0, **ppo_kwargs)
        if args.init:
            copy_imitation_weights(model, args.init)

    def actor_trainable(trainable):
        if net_policy:
            model.policy.set_actor_trainable(trainable)
        else:
            set_actor_trainable(model, trainable)

    logger = GameLogger(out / "progress.csv")
    callbacks = [logger, Saver(out, args.save_every, logger, export=net_policy)]
    if not net_policy:
        callbacks.append(CheckpointCallback(max(args.steps // 4 // args.envs, 1), str(out), name_prefix="checkpoint"))
    callbacks = CallbackList(callbacks)
    start = time.time()
    warmup_left = args.critic_warmup - model.num_timesteps
    if warmup_left > 0:
        print(f"Critic warm-up: {warmup_left:,} steps with the actor frozen")
        actor_trainable(False)
        model.learn(total_timesteps=warmup_left, callback=callbacks, reset_num_timesteps=False)
        actor_trainable(True)
    if args.critic_warmup:
        model.lr_schedule = lambda _: args.lr
    model.learn(total_timesteps=max(args.steps - model.num_timesteps, 0), callback=callbacks,
                reset_num_timesteps=False)
    model.save(out / "model.zip")
    model.save(latest)
    if net_policy:
        save_imitation_checkpoint(model, out / "policy.pt")
    logger.file.close()
    env.close()
    done = out / ("policy.pt" if net_policy else "model.zip")
    print(f"Trained to {model.num_timesteps:,} steps in {(time.time() - start) / 60:.1f} min -> {done}")


if __name__ == "__main__":
    sys.exit(main())
