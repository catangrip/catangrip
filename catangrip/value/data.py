"""Value data: sampled positions from all four players' views, labeled with who won.

Why: our value heads were trained only on positions where the encoded player is the one to
move. Search also scores positions where it isn't: LA scores END_TURN by the position after
it, which is the next player's turn. There the imitation value is off its training data, and
value-only search ends its turn instead of building (docs/search.md).

scripts/data/generate_dataset.py writes, with `value_sample = p` in the config, one file per
finished game, <matchup>/value/<game_id>.npz:

    x         (n, 1002) float16   v1 features (catangrip/encoding/v1.py) from one player's view
    won       (n,) bool           that player won the game
    to_move   (n,) bool           that player was the one to move
    ply       (n,) int32          index of the position in the game

Each sampled position gives 4 rows, one per player. float16 holds v1's values (counts, flags,
probabilities in 1/36 steps) to about 3 significant digits; models normalize inputs anyway.
"""

import json
import random
from pathlib import Path

import numpy as np

from catangrip.encoding import v1


class ValueRecorder:
    """A Catanatron game accumulator: records a random fraction of positions, all four views.

    Uses its own RNG, never the global ones, which the bots and the map use.
    """

    def __init__(self, colors, fraction, seed):
        self.colors = tuple(colors)
        self.fraction = fraction
        self.rng = random.Random(f"value:{seed}")

    def before(self, game):
        self.x, self.views, self.to_move, self.ply = [], [], [], []
        self.count = 0

    def step(self, game_before_action, action):
        ply = self.count
        self.count += 1
        if self.rng.random() >= self.fraction:
            return
        for view, color in enumerate(self.colors):
            self.x.append(v1.features(game_before_action, color))
            self.views.append(view)
            self.to_move.append(color == action.color)
            self.ply.append(ply)

    def after(self, game):
        pass

    def rows(self, winner):
        """The recorded rows, labeled with the winner's color."""
        n = len(self.x)
        won = np.array([self.colors[v] == winner for v in self.views], dtype=bool)
        x = np.stack(self.x).astype(np.float16) if n else np.zeros((0, v1.NUM_FEATURES), np.float16)
        return dict(x=x, won=won, to_move=np.array(self.to_move, dtype=bool),
                    ply=np.array(self.ply, dtype=np.int32))


def save_value_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **rows)
    tmp.rename(path)


def load_value_rows(path):
    with np.load(path) as f:
        return {k: f[k] for k in ("x", "won", "to_move", "ply")}


class ValueDataset:
    """The value files of a dataset made by scripts/data/generate_dataset.py, split by game."""

    def __init__(self, root, matchups=None, max_games_per_split=None):
        self.root = Path(root)
        metadata = json.loads((self.root / "dataset.json").read_text())
        if not metadata["config"].get("value_sample"):
            raise ValueError(f"{root} has no value data (value_sample isn't set in its config)")
        records = []
        with open(self.root / "manifest.jsonl") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    if row["status"] == "finished" and (not matchups or row["matchup"] in matchups):
                        records.append(row)
        records.sort(key=lambda r: r["game_id"])
        self.splits = {}
        for split in ("train", "val", "test"):
            rows = [r for r in records if r["split"] == split]
            self.splits[split] = rows[:max_games_per_split] if max_games_per_split else rows
        missing = [r["game_id"] for rows in self.splits.values() for r in rows
                   if not self.path(r).is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} value files missing, e.g. {self.path_of(missing[0])}")

    def path(self, record):
        return self.root / record["matchup"] / "value" / f"{record['game_id']}.npz"

    def path_of(self, game_id):
        matchup = game_id.rsplit("_", 1)[0]
        return self.root / matchup / "value" / f"{game_id}.npz"

    def batches(self, split, batch_size, seed=None, games_per_buffer=256):
        """Minibatches of x (float32), won, to_move. With a seed, games and rows are shuffled:
        rows are mixed across a buffer of `games_per_buffer` games."""
        records = list(self.splits[split])
        rng = np.random.default_rng(seed)
        if seed is not None:
            rng.shuffle(records)
        for start in range(0, len(records), games_per_buffer):
            games = [load_value_rows(self.path(r)) for r in records[start:start + games_per_buffer]]
            games = [g for g in games if len(g["won"])]
            if not games:
                continue
            buffer = {k: np.concatenate([g[k] for g in games]) for k in ("x", "won", "to_move")}
            n = len(buffer["won"])
            order = rng.permutation(n) if seed is not None else np.arange(n)
            for i in range(0, n, batch_size):
                idx = order[i:i + batch_size]
                yield dict(x=buffer["x"][idx].astype(np.float32), won=buffer["won"][idx],
                           to_move=buffer["to_move"][idx])
