"""Generate a Catanatron self-play dataset from a config file.

Usage:
    python scripts/data/generate_dataset.py configs/datasets/pilot_4p.toml
    python scripts/data/generate_dataset.py configs/datasets/milestone_4p_v1.toml --workers 8
    python scripts/data/generate_dataset.py CONFIG --max-games 2 --matchups expert_F4   # quick test

Every game's seed is derived from (config seed, matchup name, game index), so a
dataset can be regenerated exactly. Runs are resumable: games already in the
manifest are skipped, so rerunning after a crash (or after raising `games` in
the config) only plays the missing games.

Output layout (see docs/data.md, "Dataset Format"):
    <output_dir>/<name>/dataset.json
    <output_dir>/<name>/manifest.jsonl
    <output_dir>/<name>/<matchup>/parquet/<game_id>.parquet   finished games only
    <output_dir>/<name>/<matchup>/json/<game_id>.json.gz      every game, if save_json
    <output_dir>/<name>/<matchup>/value/<game_id>.npz         finished games, if value_sample > 0

Optional config settings:
    save_parquet = false   skip the per-move feature tables (default true)
    value_sample = 0.125   also record a random 12.5% of positions from all four players'
                           views, labeled with who won (catangrip/value/data.py). For training
                           a value that can score positions where it isn't the encoded
                           player's turn, as search does after END_TURN.

Players can be any registered bot code, including our own (IL:, LA:, TS:, ...).
"""

import argparse
import contextlib
import copy
import datetime
import gzip
import io
import json
import multiprocessing
import os
import platform
import random
import subprocess
import sys
import time
import tomllib
from collections import defaultdict
from pathlib import Path

import numpy as np

# Before 3.12, hash(None) depends on memory layout, which changes the order of
# Catanatron's trade options (tuples containing None) from run to run.
if sys.version_info < (3, 12):
    sys.exit("generate_dataset.py needs Python 3.12+ for reproducible games")

from catanatron import Color, Game
from catanatron.gym.accumulators import ReinforcementLearningAccumulator
from catanatron.models.map import build_map
from catanatron.players import REGISTRY
from catanatron.serialization import state_to_json
from catanatron.state_functions import get_actual_victory_points

import catangrip.evaluation  # noqa: F401, E402  registers our players (IL, LA, TS, ...)
from catangrip.value.data import ValueRecorder, save_value_rows  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
CATANATRON_DIR = REPO_ROOT / "catanatron"


class _KeepResults(ReinforcementLearningAccumulator):
    """Catanatron's per-move feature writer, keeping the tables instead of saving them."""

    def after(self, game):
        self.results = super().after(game)


def game_seed(base_seed, matchup_name, index):
    return random.Random(f"{base_seed}:{matchup_name}:{index}").randrange(2**63)


def assign_split(seed, split):
    """Deterministic train/val/test assignment for one game."""
    u = random.Random(f"split:{seed}").random()
    total = 0.0
    for name, fraction in split.items():
        total += fraction
        if u < total:
            return name
    return list(split)[-1]


def play_one(task):
    """Play one game and write its files. Runs in a worker process."""
    seed = task["seed"]
    specs = task["players"]
    game_cfg = task["game"]

    # Map generation and the bots use the global RNGs; Game(seed=...) covers
    # dice, dev cards and seat order.
    random.seed(seed)
    np.random.seed(seed % 2**32)

    colors = tuple(Color)[: len(specs)]
    players = REGISTRY.build_all(specs, colors)
    color_to_spec = {p.color: spec for p, spec in zip(players, specs)}
    game = Game(
        players,
        seed=seed,
        discard_limit=game_cfg["discard_limit"],
        vps_to_win=game_cfg["vps_to_win"],
        catan_map=build_map(game_cfg["map_type"]),
    )
    accumulators = []
    if task["save_parquet"]:
        accumulator = _KeepResults(
            colors, game_cfg["map_type"], include_board_tensor=task["include_board_tensor"]
        )
        accumulators.append(accumulator)
    if task["value_sample"] > 0:
        recorder = ValueRecorder(colors, task["value_sample"], seed)
        accumulators.append(recorder)

    start = time.time()
    with contextlib.redirect_stdout(io.StringIO()):  # Catanatron prints per game
        game.play(accumulators=accumulators)
    seconds = time.time() - start

    out_dir = Path(task["out_dir"])
    game_id = task["game_id"]
    winner = game.winning_color()
    results = getattr(accumulators[0], "results", None) if task["save_parquet"] else None

    if results is not None:
        path = out_dir / "parquet" / f"{game_id}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        results["main_df"].to_parquet(tmp, index=False)
        tmp.rename(path)
    if task["value_sample"] > 0 and winner is not None:
        save_value_rows(out_dir / "value" / f"{game_id}.npz", recorder.rows(winner))
    if task["save_json"]:
        path = out_dir / "json" / f"{game_id}.json.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as f:
            json.dump(state_to_json(game), f)
        tmp.rename(path)

    seating = list(game.state.colors)  # turn order
    return {
        "game_id": game_id,
        "matchup": task["matchup"],
        "use_for": task["use_for"],
        "split": task["split"],
        "seed": seed,
        "seating": [color_to_spec[c] for c in seating],
        "status": "finished" if winner is not None else "truncated",
        "winner_seat": seating.index(winner) if winner is not None else None,
        "winner_bot": color_to_spec[winner] if winner is not None else None,
        "final_vps": [get_actual_victory_points(game.state, c) for c in seating],
        "num_turns": game.state.num_turns,
        "num_moves": len(game.state.action_records),
        "seconds": round(seconds, 3),
    }


def catanatron_version():
    def git(*args):
        return subprocess.run(
            ["git", "-C", str(CATANATRON_DIR), *args],
            capture_output=True,
            text=True,
        ).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def check_config(config):
    sizes = {len(m["players"]) for m in config["matchups"]}
    if len(sizes) != 1:
        sys.exit(f"All matchups must have the same number of players, got {sorted(sizes)}")
    names = [m["name"] for m in config["matchups"]]
    if len(set(names)) != len(names):
        sys.exit("Matchup names must be unique")
    if abs(sum(config["split"].values()) - 1.0) > 1e-9:
        sys.exit("split fractions must add up to 1")
    if not 0 <= config.get("value_sample", 0.0) <= 1:
        sys.exit("value_sample must be between 0 and 1")
    if not config.get("save_parquet", True) and not config.get("value_sample", 0.0):
        sys.exit("save_parquet = false needs value_sample > 0, or the dataset has no rows")
    for m in config["matchups"]:
        REGISTRY.build_all(m["players"])  # fails early on an unknown bot code
        unknown = set(m["use_for"]) - {"policy", "value"}
        if unknown:
            sys.exit(f"{m['name']}: unknown use_for {sorted(unknown)}")


def _without_game_counts(config):
    config = copy.deepcopy(config)
    for m in config["matchups"]:
        m.pop("games")
    return config


def check_resume(dataset_dir, config):
    """Refuse to add games to a dataset that was made with different settings.

    Raising a matchup's `games` or adding a new matchup is fine; changing
    anything that affects existing games is not.
    """
    previous = json.loads((dataset_dir / "dataset.json").read_text())["config"]
    old, new = _without_game_counts(previous), _without_game_counts(config)
    old_matchups = {m["name"]: m for m in old.pop("matchups")}
    new_matchups = {m["name"]: m for m in new.pop("matchups")}
    problems = [f"setting '{k}'" for k in old.keys() | new.keys() if old.get(k) != new.get(k)]
    problems += [
        f"matchup '{name}'"
        for name, m in old_matchups.items()
        if name in new_matchups and new_matchups[name] != m
    ]
    if problems:
        sys.exit(
            f"{dataset_dir} was made with different settings ({', '.join(problems)}).\n"
            "Give the dataset a new name, or delete the old one."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--max-games", type=int, help="cap games per matchup (for testing)")
    parser.add_argument("--matchups", nargs="+", help="only run these matchups")
    args = parser.parse_args()

    config = tomllib.loads(args.config.read_text())
    check_config(config)

    dataset_dir = REPO_ROOT / config["output_dir"] / config["name"]
    manifest_path = dataset_dir / "manifest.jsonl"
    if (dataset_dir / "dataset.json").exists():
        check_resume(dataset_dir, config)
    else:
        dataset_dir.mkdir(parents=True, exist_ok=True)
        info = {
            "config": config,
            "config_file": str(args.config),
            "catanatron": catanatron_version(),
            "python": platform.python_version(),
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        (dataset_dir / "dataset.json").write_text(json.dumps(info, indent=2) + "\n")

    done = set()
    if manifest_path.exists():
        with open(manifest_path) as f:
            done = {json.loads(line)["game_id"] for line in f if line.strip()}

    tasks = []
    for m in config["matchups"]:
        if args.matchups and m["name"] not in args.matchups:
            continue
        num_games = min(m["games"], args.max_games or m["games"])
        for i in range(num_games):
            game_id = f"{m['name']}_{i:06d}"
            if game_id in done:
                continue
            seed = game_seed(config["seed"], m["name"], i)
            tasks.append(
                {
                    "game_id": game_id,
                    "matchup": m["name"],
                    "players": m["players"],
                    "use_for": m["use_for"],
                    "seed": seed,
                    "split": assign_split(seed, config["split"]),
                    "game": config["game"],
                    "include_board_tensor": config["include_board_tensor"],
                    "save_json": config["save_json"],
                    "save_parquet": config.get("save_parquet", True),
                    "value_sample": config.get("value_sample", 0.0),
                    "out_dir": str(dataset_dir / m["name"]),
                }
            )

    print(f"{dataset_dir}: {len(done)} games already done, {len(tasks)} to play "
          f"with {args.workers} workers")
    if not tasks:
        return

    # Bots break ties between equally good moves by iteration order over sets,
    # which depends on Python's string hash seed. Fresh ("spawn") workers pick
    # up the fixed seed, so every game is reproducible from its own seed.
    os.environ["PYTHONHASHSEED"] = "0"
    context = multiprocessing.get_context("spawn")

    stats = defaultdict(lambda: {"finished": 0, "truncated": 0, "seconds": 0.0})
    start = time.time()
    with context.Pool(args.workers) as pool, open(manifest_path, "a") as manifest:
        for n, row in enumerate(pool.imap_unordered(play_one, tasks), 1):
            manifest.write(json.dumps(row) + "\n")
            manifest.flush()
            s = stats[row["matchup"]]
            s[row["status"]] += 1
            s["seconds"] += row["seconds"]
            if n % 10 == 0 or n == len(tasks):
                elapsed = time.time() - start
                eta = elapsed / n * (len(tasks) - n)
                print(f"  {n}/{len(tasks)} games, {elapsed:.0f}s elapsed, ~{eta:.0f}s left",
                      flush=True)

    print(f"\n{'matchup':<20} {'finished':>8} {'truncated':>9} {'sec/game':>9}")
    for name, s in stats.items():
        played = s["finished"] + s["truncated"]
        print(f"{name:<20} {s['finished']:>8} {s['truncated']:>9} {s['seconds'] / played:>9.2f}")


if __name__ == "__main__":
    main()
