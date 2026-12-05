"""Load a generated dataset's per-game parquet files into one compact pandas DataFrame.

Usage:
    python scripts/data/inspect_dataset.py data/raw/milestone_4p_v1                    # all splits
    python scripts/data/inspect_dataset.py data/raw/milestone_4p_v1 --splits train val
    python scripts/data/inspect_dataset.py data/raw/pilot_4p --use-for policy --out data/processed/pilot_policy

    # From Python (e.g. a notebook or training script):
    import sys; sys.path.insert(0, "scripts/data")
    from inspect_dataset import load_dataset
    df = load_dataset("data/raw/milestone_4p_v1", splits=["train"])
    X = df.filter(regex="^F_").to_numpy()      # (N, 1002) uint8
    y = df["ACTION"].to_numpy()                # (N,) int16, 0..369

INPUT
    A dataset directory written by scripts/data/generate_dataset.py, e.g. data/raw/milestone_4p_v1:
        manifest.jsonl                        one line per game: split, use_for, status, seating, ...
        <matchup>/parquet/<game_id>.parquet   one row per move, every column float64
        <matchup>/json/<game_id>.json.gz      full game log; only read for acting_seat / acting_bot
    Only games with status "finished" have a parquet file; truncated games are skipped.
    The JSON logs are needed for the acting_* columns (generate with save_json = true, the
    default). Without them, pass acting_player=False / --no-acting-player.

OUTPUT
    load_dataset() returns one pandas DataFrame, one row per move, rows grouped by game in
    game_id order and in move order within a game. Columns, in this order:

        game_id, matchup, split   category   where the row came from (copied from the manifest)
        move_idx                  int16      position of the move in its game. Row move_idx of a
                                             game is action_records[move_idx] in its JSON log.
        policy_ok                 bool       True if the game's use_for includes "policy", i.e.
                                             every seat is a strong bot and the move is worth
                                             imitating. The value net can use every row.
        acting_seat               int8       seat of the player making the move, 0..3 in turn order
                                             (seat 0 moves first). This is the absolute seat; in the
                                             F_ columns the mover is always P0.
        acting_bot                category   bot in that seat, i.e. its strength: "AB" (AlphaBeta),
                                             "F" (ValueFunction), "W" (WeightedRandom), "R" (Random)
        F_* (1,002 columns)       uint8      state before the move, from the mover's view (P0).
                                             Lossless: every feature is a 0/1 flag or a small count,
                                             except F_TILE<k>_PROBA, which is stored as pips (0-5),
                                             i.e. probability * 36. Divide by 36 to get it back.
        BT_* (4,620, optional)    float32    board tensor, only with board_tensor=True and only if the
                                             dataset was generated with include_board_tensor = true
        ACTION                    int16      index of the move taken, 0..369 (policy target)
        ACTION_TYPE               int8       type of the move taken
        RETURN                    int8       +1 if the mover won the game, -1 otherwise (value target)
        VICTORY_POINTS_RETURN, TOURNAMENT_RETURN, DISCOUNTED_*
                                  float32    Catanatron's other return columns, unchanged

    The command line writes the same DataFrame to <out>/<split>.parquet, one file per split
    (default out: data/processed/<dataset name>/). Reading one of those back with
    pd.read_parquet() is much faster than reading thousands of per-game files.

    Memory: about 1 KB per row (vs 8 KB as float64), so 3.4M rows is about 3.4 GB.
"""

import argparse
import gzip
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]

# Catanatron's tile probabilities are pips / 36 (a 6 or 8 has 5 pips -> 5/36).
PIPS_PER_PROBABILITY = 36
# Target columns and their compact dtypes. RETURN is exactly +1 or -1.
TARGET_DTYPES = {
    "ACTION": np.int16,
    "ACTION_TYPE": np.int8,
    "RETURN": np.int8,
}


def read_manifest(dataset_dir, splits=None, use_for=None, matchups=None):
    """The manifest rows of finished games that pass the filters, sorted by game_id."""
    games = {}
    with open(dataset_dir / "manifest.jsonl") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                games[row["game_id"]] = row
    selected = [
        g
        for g in games.values()
        if g["status"] == "finished"
        and (splits is None or g["split"] in splits)
        and (use_for is None or use_for in g["use_for"])
        and (matchups is None or g["matchup"] in matchups)
    ]
    return sorted(selected, key=lambda g: g["game_id"])


def _to_uint8(values, name):
    """Convert float64 features that hold small whole numbers to uint8, failing loudly if lossy."""
    rounded = np.rint(values)
    if np.abs(values - rounded).max(initial=0) > 1e-6 or rounded.min(initial=0) < 0 or rounded.max(initial=0) > 255:
        raise ValueError(f"{name}: features are not whole numbers in 0..255, so uint8 would lose information")
    return rounded.astype(np.uint8)


def _read_game(path, feature_columns, proba_mask, board_tensor):
    """Read one game's parquet file. Returns (features uint8, targets dict, board tensor or None)."""
    table = pq.read_table(path)
    names = table.column_names
    game_features = [c for c in names if c.startswith("F_")]
    if game_features != feature_columns:
        raise ValueError(f"{path}: feature columns differ from the first game's")

    features = np.column_stack([table.column(c).to_numpy() for c in feature_columns])
    features[:, proba_mask] *= PIPS_PER_PROBABILITY
    features = _to_uint8(features, path.name)

    targets = {}
    for c in names:
        if not c.startswith(("F_", "BT_")):
            dtype = TARGET_DTYPES.get(c, np.float32)
            targets[c] = table.column(c).to_numpy().astype(dtype)

    tensor = None
    if board_tensor:
        bt_columns = [c for c in names if c.startswith("BT_")]
        if not bt_columns:
            raise ValueError(f"{path}: no BT_ columns; the dataset was made with include_board_tensor = false")
        tensor = np.column_stack([table.column(c).to_numpy() for c in bt_columns]).astype(np.float32)
    return features, targets, tensor


def _read_acting_seats(json_path, num_rows):
    """Seat (0..3, turn order) of the player who made each move, from the game's JSON log.

    Row i of a game's parquet file is the state before action_records[i], and each record
    starts with the acting color. The log's "colors" list is the seating in turn order.
    """
    with gzip.open(json_path, "rt") as f:
        log = json.load(f)
    records = log["action_records"]
    if len(records) != num_rows:
        raise ValueError(f"{json_path}: {len(records)} moves in the log but {num_rows} parquet rows")
    seat_of = {color: seat for seat, color in enumerate(log["colors"])}
    return np.array([seat_of[record[0][0]] for record in records], dtype=np.int8)


def load_dataset(
    dataset_dir,
    splits=None,
    use_for=None,
    matchups=None,
    board_tensor=False,
    acting_player=True,
    workers=None,
):
    """Load a dataset into one compact DataFrame. See the module docstring for the columns.

    dataset_dir: folder written by generate_dataset.py, e.g. "data/raw/milestone_4p_v1"
    splits:      e.g. ["train"] or ["train", "val"]; None keeps all
    use_for:     "policy" keeps only games marked for policy training; None keeps all
    matchups:    e.g. ["expert_AB4"]; None keeps all
    board_tensor: also load the BT_ columns (needs include_board_tensor = true at generation)
    acting_player: add acting_seat and acting_bot (needs the JSON logs, save_json = true)
    workers:     threads reading files in parallel; defaults to the number of CPUs
    """
    dataset_dir = Path(dataset_dir)
    games = read_manifest(dataset_dir, splits, use_for, matchups)
    paths = [dataset_dir / g["matchup"] / "parquet" / f"{g['game_id']}.parquet" for g in games]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} finished games have no parquet file, e.g. {missing[0]}")
    if not games:
        raise ValueError(f"No finished games in {dataset_dir} match the filters")

    # Column order comes from the first game and every other game must match it.
    feature_columns = [c for c in pq.read_schema(paths[0]).names if c.startswith("F_")]
    proba_mask = np.array([c.endswith("_PROBA") for c in feature_columns])

    def read(i):
        result = _read_game(paths[i], feature_columns, proba_mask, board_tensor)
        if not acting_player:
            return result, None
        json_path = dataset_dir / games[i]["matchup"] / "json" / f"{games[i]['game_id']}.json.gz"
        if not json_path.exists():
            raise FileNotFoundError(f"{json_path} is missing; rerun with acting_player=False / --no-acting-player")
        return result, _read_acting_seats(json_path, len(result[0]))

    with ThreadPoolExecutor(workers or os.cpu_count()) as pool:
        outputs = list(pool.map(read, range(len(paths))))
    results = [result for result, _ in outputs]

    lengths = np.array([len(features) for features, _, _ in results])
    meta = pd.DataFrame(
        {
            "game_id": pd.Categorical(np.repeat([g["game_id"] for g in games], lengths)),
            "matchup": pd.Categorical(np.repeat([g["matchup"] for g in games], lengths)),
            "split": pd.Categorical(np.repeat([g["split"] for g in games], lengths)),
            "move_idx": np.concatenate([np.arange(n, dtype=np.int16) for n in lengths]),
            "policy_ok": np.repeat(["policy" in g["use_for"] for g in games], lengths),
        }
    )
    if acting_player:
        # The manifest's seating lists the bot in each seat, in the same turn order as the log.
        seats = [s for _, s in outputs]
        meta["acting_seat"] = np.concatenate(seats)
        meta["acting_bot"] = pd.Categorical(
            np.concatenate([np.array(g["seating"])[s] for g, s in zip(games, seats)])
        )
    # One 2D array -> one uint8 block in the DataFrame, so .to_numpy() on F_ columns is cheap.
    features = pd.DataFrame(np.concatenate([r[0] for r in results]), columns=feature_columns, copy=False)
    parts = [meta, features]
    if board_tensor:
        bt = np.concatenate([r[2] for r in results])
        parts.append(pd.DataFrame(bt, columns=[f"BT_{i}" for i in range(bt.shape[1])], copy=False))
    target_names = list(results[0][1])
    parts.append(pd.DataFrame({c: np.concatenate([r[1][c] for r in results]) for c in target_names}))
    return pd.concat(parts, axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dataset_dir", type=Path, help="e.g. data/raw/milestone_4p_v1")
    parser.add_argument("--splits", nargs="+", help="only these splits (default: all)")
    parser.add_argument("--use-for", choices=["policy", "value"], help="only games marked for this use")
    parser.add_argument("--matchups", nargs="+", help="only these matchups")
    parser.add_argument("--board-tensor", action="store_true", help="also load the BT_ columns")
    parser.add_argument("--no-acting-player", action="store_true",
                        help="skip acting_seat / acting_bot (for datasets made without JSON logs)")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--out", type=Path, help="output folder (default: data/processed/<dataset name>)")
    args = parser.parse_args()

    start = time.time()
    df = load_dataset(
        args.dataset_dir,
        args.splits,
        args.use_for,
        args.matchups,
        args.board_tensor,
        acting_player=not args.no_acting_player,
        workers=args.workers,
    )
    print(
        f"Loaded {len(df):,} rows from {df['game_id'].nunique():,} games in {time.time() - start:.1f}s, "
        f"{df.memory_usage(deep=True).sum() / 1e6:,.0f} MB in memory"
    )

    out = args.out or REPO_ROOT / "data" / "processed" / args.dataset_dir.name
    out.mkdir(parents=True, exist_ok=True)
    for split, part in df.groupby("split", observed=True):
        path = out / f"{split}.parquet"
        part.reset_index(drop=True).to_parquet(path, compression="zstd", index=False)
        print(f"  {path}: {len(part):,} rows, {part['game_id'].nunique():,} games")


if __name__ == "__main__":
    sys.exit(main())
