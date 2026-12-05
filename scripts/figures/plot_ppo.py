"""Plot PPO learning curves: rolling win rate and final VPs against training steps.

Usage:
    python scripts/figures/plot_ppo.py --runs scratch_vsR il_vsR --out runs/figures/ppo_vsR.png
    python scripts/figures/plot_ppo.py --runs il_vsF_naive il_vsF_careful --baseline 0.15 --out runs/figures/ppo_vsF.png

INPUT
    runs/rl/<run>/progress.csv for each --runs name (written by scripts/train/train_ppo.py).
    --baseline: an optional horizontal line on the win-rate plot, e.g. the imitation model's
    win rate against the same opponents. A gray dashed line marks 25%, equal strength.

OUTPUT
    One PNG (--out) with two panels: win rate over the last 100 training games, and mean
    final VPs over the last 100 training games, both against training steps.
    Training games are played by the sampling (exploring) policy, so they run a bit below the
    greedy policy that scripts/evaluate/evaluate.py measures.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=float, help="e.g. the imitation model's win rate")
    parser.add_argument("--baseline-label", default="imitation model, no RL")
    args = parser.parse_args()

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    for run in args.runs:
        df = pd.read_csv(REPO_ROOT / "runs" / "rl" / run / "progress.csv")
        left.plot(df["timesteps"], df["win_rate_100"], label=run)
        right.plot(df["timesteps"], df["mean_vps_100"], label=run)
    left.axhline(0.25, color="gray", linestyle="--", linewidth=1, label="equal strength (25%)")
    if args.baseline is not None:
        left.axhline(args.baseline, color="black", linestyle=":", linewidth=1, label=args.baseline_label)
    left.set(xlabel="training steps (our decisions)", ylabel="win rate, last 100 training games", ylim=(0, 1))
    right.set(xlabel="training steps (our decisions)", ylabel="final VP, last 100 training games")
    left.legend(fontsize=8)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    sys.exit(main())
