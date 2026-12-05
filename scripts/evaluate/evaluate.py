"""Evaluate bots against a ladder of opponents and print a win-rate table.

Usage:
    python scripts/evaluate/evaluate.py --candidates R W F AB --opponents R F AB --games 200
    python scripts/evaluate/evaluate.py --candidates F --opponents F --games 4 --workers 2   # quick test

Each candidate plays --games 4-player games against three copies of each opponent,
on random boards with shuffled seats, with --workers games running at once.
Every game is saved as one JSON line in runs/eval/<candidate>_vs_3x<opponent>.jsonl.

Runs are resumable: games already saved for the same --seed are skipped, so
rerunning after a crash (or with more --games) only plays the missing games.

At the end the table is printed and saved to runs/eval/matrix.md, with all the
numbers in runs/eval/summary.csv. A candidate as strong as its opponents wins about 25%.
"""

import argparse
import csv
import datetime
import json
import os
import platform
import random
import re
import sys
import time
from pathlib import Path

from catangrip.evaluation.harness import (
    is_valid_record,
    make_tasks,
    matrix_table,
    play_many,
    summarize,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SUMMARY_FIELDS = ["candidate", "opponent", "games", "wins", "win_rate", "ci_low", "ci_high",
                  "avg_place", "avg_vps", "truncated", "seat_counts", "sec_per_game"]


def safe_name(spec):
    """'AB:depth=3' -> 'AB-depth-3' (Windows doesn't allow ':' in file names)."""
    return re.sub(r"[^A-Za-z0-9_]+", "-", spec)


def table_label(opponent):
    """'F' -> '3x F' (three copies); 'F+AB+W' -> 'F+AB+W' (a mixed table)."""
    return opponent if "+" in opponent else f"3x {opponent}"


def cell_path(out_dir, candidate, opponent):
    table = f"mix-{safe_name(opponent)}" if "+" in opponent else f"3x{safe_name(opponent)}"
    return out_dir / f"{safe_name(candidate)}_vs_{table}.jsonl"


def load_saved(path, base_seed):
    """Games already saved in `path` that belong to a run with this seed."""
    if not path.exists():
        return []
    with open(path) as f:
        records = [json.loads(line) for line in f if line.strip()]
    return [r for r in records if is_valid_record(r, base_seed)]


def duration(seconds):
    """3725 -> '1h02m', 185 -> '3m05s', 42 -> '42s'."""
    seconds = int(seconds)
    if seconds >= 3600:
        return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"
    if seconds >= 60:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds}s"


def play_and_save(tasks, games, out_dir, workers):
    """Play the tasks, appending each game to its matchup's file as soon as it finishes."""
    files = {}
    start = last_print = time.time()
    try:
        for n, record in enumerate(play_many(tasks, workers), 1):
            cell = (record["candidate"], record["opponent"])
            if cell not in files:
                files[cell] = open(cell_path(out_dir, *cell), "a")
            files[cell].write(json.dumps(record) + "\n")
            files[cell].flush()  # saved right away, so a crash loses nothing
            games[cell].append(record)

            now = time.time()
            if now - last_print >= 10 or n == len(tasks):
                elapsed = now - start
                left = elapsed / n * (len(tasks) - n)
                print(f"  {n}/{len(tasks)} games, {duration(elapsed)} elapsed, "
                      f"~{duration(left)} left", flush=True)
                last_print = now
    finally:
        for f in files.values():
            f.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--candidates", nargs="+", required=True, help="bot codes to evaluate")
    parser.add_argument("--opponents", "--opponent", nargs="+", default=["R", "F", "AB"],
                        help="bot codes to play against, three copies each (default: R F AB); "
                             "join three codes with '+' for a mixed table, e.g. F+AB+W")
    parser.add_argument("--games", type=int, default=200, help="games per candidate per opponent")
    parser.add_argument("--seed", type=int, default=230)
    parser.add_argument("--workers", type=int, default=os.cpu_count(),
                        help="games to play at once (default: number of CPU cores)")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "eval")
    parser.add_argument("--no-play", action="store_true",
                        help="play nothing; summarize the games already saved (e.g. after a timeout)")
    args = parser.parse_args()

    if sys.version_info < (3, 12):
        print("Warning: Python < 3.12, so games are not exactly reproducible from their "
              "seeds. Use Python 3.12+ for the numbers you report.\n")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cells = [(c, o) for c in args.candidates for o in args.opponents]

    # Resume: reuse games already saved for this seed, play only the missing ones.
    games = {}
    for c, o in cells:
        saved = load_saved(cell_path(args.out_dir, c, o), args.seed)
        games[(c, o)] = [r for r in saved if r["index"] < args.games]
    done = {(r["candidate"], r["opponent"], r["index"]) for cell in cells for r in games[cell]}
    tasks = [t for t in make_tasks(args.candidates, args.opponents, args.games, args.seed)
             if (t["candidate"], t["opponent"], t["index"]) not in done]
    # Mix slow and fast matchups so the time estimate is fair from the start.
    random.Random(args.seed).shuffle(tasks)

    print(f"{len(cells)} matchups x {args.games} games: {len(done)} already saved, "
          f"{len(tasks)} to play with {args.workers} workers -> {args.out_dir}")
    if args.no_play:
        tasks = []
    if tasks:
        try:
            play_and_save(tasks, games, args.out_dir, args.workers)
        except KeyboardInterrupt:
            sys.exit("\nStopped. Finished games are saved; rerun the same command to continue.")

    summaries = [summarize(sorted(games[cell], key=lambda g: g["index"]))
                 for cell in cells if games[cell]]

    print(f"\n{'candidate':<12} {'opponent':<10} {'games':>5} {'win rate':>8} {'95% CI':>15} "
          f"{'avg place':>9} {'avg VPs':>7} {'truncated':>9} {'sec/game':>8}")
    for s in summaries:
        ci = f"{s['ci_low']:.0%} - {s['ci_high']:.0%}"
        print(f"{s['candidate']:<12} {table_label(s['opponent']):<10} {s['games']:>5} "
              f"{s['win_rate']:>8.0%} {ci:>15} {s['avg_place']:>9.2f} {s['avg_vps']:>7.1f} "
              f"{s['truncated']:>9} {s['sec_per_game']:>8.1f}")

    table = matrix_table(summaries, args.candidates, args.opponents)
    print(f"\nWin rate (95% CI). Even strength = 25%.\n{table}")

    with open(args.out_dir / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for s in summaries:
            row = {k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()}
            row["seat_counts"] = "/".join(map(str, s["seat_counts"]))
            writer.writerow(row)
    (args.out_dir / "matrix.md").write_text(
        "# Win rates against 3 copies of each opponent\n\n"
        "Each cell: win rate (95% Wilson CI). An agent as strong as its opponents wins 25%.\n\n"
        f"{table}\n\n"
        f"Games per cell: {args.games}. Seed: {args.seed}. Python {platform.python_version()}. "
        f"Made {datetime.date.today()}.\n",
        encoding="utf-8",
    )
    print(f"\nSaved {args.out_dir / 'matrix.md'} and {args.out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
