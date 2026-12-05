"""How often do candidates make the move F would make? Played live against 3x F.

Usage:
    M=models
    python scripts/evaluate/agreement_with_f.py --candidates F IL:$M/action_balanced/best.pt --games 100

F as a candidate is the sanity check: it agrees with itself except on random moves
(dice and robber steals), where F's score is a fresh random draw each time.

Each game is saved as one JSON line, with every candidate decision, in
runs/f_agreement/<candidate>.jsonl; the tables are printed and saved to
runs/f_agreement/agreement.md. What the columns mean: catangrip/evaluation/agreement.py.
"""

import argparse
import datetime
import json
import os
import platform
import random
import re
import time
from collections import defaultdict
from pathlib import Path

from catangrip.evaluation.agreement import (
    agreement_table,
    costly_per_game,
    make_tasks,
    play_recorded,
    summarize,
)
from catangrip.evaluation.harness import play_many, wilson_interval

REPO_ROOT = Path(__file__).resolve().parents[2]


def safe_name(spec):
    """Same as scripts/evaluate/evaluate.py: file-name-safe version of a bot code."""
    return re.sub(r"[^A-Za-z0-9_]+", "-", spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--candidates", nargs="+", required=True, help="bot codes to check")
    parser.add_argument("--games", type=int, default=100, help="games per candidate")
    parser.add_argument("--seed", type=int, default=230)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "f_agreement")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tasks = make_tasks(args.candidates, args.games, args.seed)
    random.Random(args.seed).shuffle(tasks)  # mix slow and fast candidates
    print(f"{len(tasks)} games with {args.workers} workers -> {args.out_dir}", flush=True)

    records = defaultdict(list)
    start = last_print = time.time()
    for n, record in enumerate(play_many(tasks, args.workers, play=play_recorded), 1):
        records[record["candidate"]].append(record)
        if time.time() - last_print >= 10 or n == len(tasks):
            print(f"  {n}/{len(tasks)} games, {time.time() - start:.0f}s", flush=True)
            last_print = time.time()

    sections = []
    for candidate in args.candidates:
        games = sorted(records[candidate], key=lambda r: r["index"])
        with open(args.out_dir / f"{safe_name(candidate)}.jsonl", "w") as f:
            for g in games:
                f.write(json.dumps(g) + "\n")
        decisions = [d for g in games for d in g["decisions"]]
        rows = summarize(decisions)
        wins = sum(g["won"] for g in games)
        low, high = wilson_interval(wins, len(games))
        header = (
            f"### {candidate}\n\n"
            f"{len(games)} games against 3x F, {len(decisions)} decisions with a choice. "
            f"Agrees with F on {rows[-1]['agree']:.0%} of them; "
            f"{costly_per_game(games):.1f} costly mistakes (VP or production) per game. "
            f"Won {wins / len(games):.0%} ({low:.0%}-{high:.0%}) of these games."
        )
        sections.append(f"{header}\n\n{agreement_table(rows)}")
        print(f"\n{sections[-1]}")

    (args.out_dir / "agreement.md").write_text(
        "# Agreement with F in games against 3x F\n\n"
        + "\n\n".join(sections)
        + f"\n\nSeed: {args.seed}. Python {platform.python_version()}. "
        f"Made {datetime.date.today()}.\n",
        encoding="utf-8",
    )
    print(f"\nSaved {args.out_dir / 'agreement.md'}")


if __name__ == "__main__":
    main()
