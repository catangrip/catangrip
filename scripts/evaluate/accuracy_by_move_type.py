"""How often each checkpoint picks the bot's move, broken down by move type, on the same games.

Usage:
    python scripts/evaluate/accuracy_by_move_type.py data/raw/il_f4_v2 \
        --checkpoints runs/il_f4_v2_action_balanced_l3x512_<jobid>/best.pt \
                      models/gnn_imitation/best.pt
    python scripts/evaluate/accuracy_by_move_type.py data/raw/pilot_4p --checkpoints <ckpt> --max-games 20

Why: the trainer's test_metrics.json gives accuracy overall and per matchup, on each model's own
dataset. Two models trained on different datasets can't be compared that way, and the overall
number is dominated by easy moves (rolling, ending the turn). This scores every checkpoint on
the same split of one dataset and shows where they differ, e.g. on building moves.

INPUT
    A raw dataset folder (scripts/data/generate_dataset.py output; needs the JSON logs) and one or
    more checkpoints from scripts/train/train_imitation.py. Only policy rows (games marked
    for policy) are scored. Accuracy is unmasked, like the trainer's: the top move over all 370.

OUTPUT
    A table per move type: how many test moves had that type, and each checkpoint's top-1
    accuracy on them. "type ok" is how often the top move at least has the right type
    (e.g. a settlement, wherever). --json writes the same numbers to a file.

Cost: reads every game of the split once (about 10,000 moves/s); --max-games caps games per split.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from catangrip.encoding.actions import ACTIONS  # noqa: E402
from catangrip.imitation.data import GameDataset, snapshot_dataset  # noqa: E402
from catangrip.imitation.model import load_checkpoint  # noqa: E402

ACTION_TYPE = np.array([kind.name for kind, _ in ACTIONS])
BUILDS = ("BUILD_SETTLEMENT", "BUILD_CITY", "BUILD_ROAD")


def score(dataset_dir, checkpoints, split="test", max_games=None, batch_size=4096):
    """{checkpoint: {move type: [moves, top1 correct, type correct]}}, plus "ALL" and "BUILD_*"."""
    snapshot = snapshot_dataset(Path(dataset_dir), max_games_per_split=max_games)
    dataset = GameDataset(Path(dataset_dir), snapshot)
    models = {}
    for path in checkpoints:
        model, checkpoint = load_checkpoint(path)
        if list(checkpoint["feature_columns"]) != dataset.features:
            raise ValueError(f"{path} was trained on different features than {dataset_dir}")
        models[str(path)] = model
    counts = {path: defaultdict(lambda: [0, 0, 0]) for path in models}
    games = 0
    for _, game in dataset.games(split):
        games += 1
        keep = game["policy_ok"]
        x, actions = game["x"][keep], game["actions"][keep]
        if not len(actions):
            continue
        true_type = ACTION_TYPE[actions]
        for path, model in models.items():
            with torch.no_grad():
                top = np.concatenate([
                    model(torch.as_tensor(x[i:i + batch_size]))["logits"].argmax(-1).numpy()
                    for i in range(0, len(x), batch_size)
                ])
            right, type_right = top == actions, ACTION_TYPE[top] == true_type
            for kind in np.unique(true_type):
                rows = true_type == kind
                groups = [kind, "ALL"] + (["BUILD_*"] if kind in BUILDS else [])
                for group in groups:
                    c = counts[path][group]
                    c[0] += int(rows.sum())
                    c[1] += int(right[rows].sum())
                    c[2] += int(type_right[rows].sum())
    if not games:
        raise ValueError(f"no {split} games in {dataset_dir}")
    return {path: dict(c) for path, c in counts.items()}, games


def table(results, games, split):
    paths = list(results)
    total = results[paths[0]]["ALL"][0]
    names = [f"[{i + 1}]" for i in range(len(paths))]
    lines = [f"{split}: {games} games, {total:,} policy moves"]
    lines += [f"  {name} {path}" for name, path in zip(names, paths)]
    header = f"\n{'move type':<22} {'moves':>9} {'share':>6}" + "".join(
        f" {name + ' top1':>10} {name + ' type ok':>13}" for name in names)
    lines.append(header)
    groups = sorted((g for g in results[paths[0]] if g not in ("ALL", "BUILD_*")),
                    key=lambda g: -results[paths[0]][g][0])
    for group in ["ALL", "BUILD_*"] + groups:
        if group not in results[paths[0]]:
            continue
        n = results[paths[0]][group][0]
        row = f"{group:<22} {n:>9,} {n / total:>6.1%}"
        for path in paths:
            _, right, type_right = results[path][group]
            row += f" {right / n:>10.1%} {type_right / n:>13.1%}"
        lines.append(row)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dataset_dir", type=Path, help="raw dataset, e.g. data/raw/il_f4_v2")
    parser.add_argument("--checkpoints", nargs="+", required=True, type=Path)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--max-games", type=int, help="cap games per split (quick look)")
    parser.add_argument("--json", type=Path, help="also write the numbers here")
    args = parser.parse_args()

    results, games = score(args.dataset_dir, args.checkpoints, args.split, args.max_games)
    print(table(results, games, args.split))
    if args.json:
        args.json.write_text(json.dumps({"split": args.split, "games": games, "results": results}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
