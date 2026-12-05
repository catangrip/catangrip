"""Bounded-memory readers for Deepro's raw game datasets. Source files are read-only."""
from __future__ import annotations

import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

# The action space lives in catangrip/encoding/actions.py (shared with search, RL and
# evaluation); re-exported here so existing imports keep working.
from catangrip.encoding.actions import (  # noqa: F401
    ACTION_ENCODING,
    ACTION_INDEX,
    ACTIONS,
    COLORS,
    relative_action,
)


def snapshot_dataset(root, allow_partial=False, max_games_per_split=None):
    root = Path(root)
    metadata = json.loads((root / "dataset.json").read_text(encoding="utf-8-sig"))
    config = metadata["config"]
    if config["game"]["map_type"] != "BASE" or any(
        len(m["players"]) != 4 for m in config["matchups"]
    ):
        raise ValueError("Deepro training currently supports four-player BASE games only.")
    expected = {
        f"{m['name']}_{i:06d}"
        for m in config["matchups"] for i in range(m["games"])
    }
    content = (root / "manifest.jsonl").read_bytes()
    lines = content.splitlines()
    records = []
    seen = set()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if allow_partial and i == len(lines) - 1 and not content.endswith(b"\n"):
                break
            raise ValueError(f"Invalid manifest JSON at line {i + 1}") from None
        game_id = row["game_id"]
        if game_id in seen:
            raise ValueError(f"Duplicate game_id in manifest: {game_id}")
        if game_id not in expected:
            raise ValueError(f"Unexpected game_id in manifest: {game_id}")
        if row["split"] not in ("train", "val", "test"):
            raise ValueError(f"Invalid split for {game_id}")
        if row["status"] not in ("finished", "truncated"):
            raise ValueError(f"Invalid status for {game_id}")
        seen.add(game_id)
        records.append(row)
    if seen != expected and not allow_partial:
        raise ValueError(
            f"Dataset incomplete: {len(seen)}/{len(expected)} games recorded. "
            "Wait for generation or explicitly use --allow-partial."
        )
    records.sort(key=lambda r: r["game_id"])
    selected = []
    split_counts = Counter()
    for row in records:
        if row["status"] != "finished":
            continue
        if max_games_per_split and split_counts[row["split"]] >= max_games_per_split:
            continue
        selected.append(row)
        split_counts[row["split"]] += 1
    for split in ("train", "val"):
        rows = [r for r in selected if r["split"] == split]
        if not rows or not any("policy" in r["use_for"] for r in rows):
            raise ValueError(f"Need finished games and expert policy examples in {split}.")
    return {
        "metadata": metadata, "records": selected, "recorded_games": len(records),
        "expected_games": len(expected), "partial": seen != expected,
    }


class GameDataset:
    """Read at most one game's feature table at a time, then yield minibatches."""

    def __init__(self, root, snapshot):
        self.root = Path(root)
        self.snapshot = snapshot
        self.records = snapshot["records"]
        first = self.path(self.records[0], "parquet")
        self.features = [c for c in pq.read_schema(first).names if c.startswith("F_")]
        if not self.features:
            raise ValueError("No F_* feature columns.")
        for record in self.records:
            for kind in ("parquet", "json"):
                if not self.path(record, kind).is_file():
                    raise FileNotFoundError(self.path(record, kind))
            names = pq.read_schema(self.path(record, "parquet")).names
            if [c for c in names if c.startswith("F_")] != self.features:
                raise ValueError(f"Feature schema differs in {record['game_id']}")
            if not {"ACTION", "RETURN"}.issubset(names):
                raise ValueError(f"Missing targets in {record['game_id']}")

    def path(self, record, kind):
        suffix = ".parquet" if kind == "parquet" else ".json.gz"
        return self.root / record["matchup"] / kind / (record["game_id"] + suffix)

    def read_game(self, record):
        table = pq.read_table(
            self.path(record, "parquet"), columns=self.features + ["ACTION", "RETURN"]
        )
        x = np.column_stack([table[c].to_numpy() for c in self.features]).astype(np.float32)
        raw_actions = table["ACTION"].to_numpy()
        returns = table["RETURN"].to_numpy().astype(np.float32)
        if (not np.isfinite(x).all() or not np.isfinite(raw_actions).all()
                or not np.isin(returns, [-1, 1]).all()):
            raise ValueError(f"Invalid features/targets in {record['game_id']}")
        if not ((raw_actions >= 0) & (raw_actions < len(ACTIONS))
                & (raw_actions == np.floor(raw_actions))).all():
            raise ValueError(f"Invalid action labels in {record['game_id']}")
        with gzip.open(self.path(record, "json"), "rt", encoding="utf-8") as stream:
            log = json.load(stream)
        seating = log["colors"]
        if len(seating) != 4 or set(seating) != {c.value for c in COLORS}:
            raise ValueError(f"Invalid seating in {record['game_id']}")
        if len(log["action_records"]) != len(x) or not len(x):
            raise ValueError(f"Log/parquet row mismatch in {record['game_id']}")
        seats = np.array(
            [seating.index(r[0][0]) for r in log["action_records"]], dtype=np.int64
        )
        actions = np.array([
            relative_action(a, seating, int(s)) for a, s in zip(raw_actions, seats)
        ], dtype=np.int64)
        bots = np.array([record["seating"][int(s)] for s in seats])
        points = np.asarray(record["final_vps"], dtype=np.float32)[seats]
        points /= self.snapshot["metadata"]["config"]["game"]["vps_to_win"]
        policy_ok = np.full(len(x), "policy" in record["use_for"], dtype=bool)
        return dict(x=x, actions=actions, returns=returns, bots=bots,
                    points=points, policy_ok=policy_ok,
                    matchups=np.full(len(x), record["matchup"]))

    def games(self, split, seed=None):
        records = [r for r in self.records if r["split"] == split]
        if seed is not None:
            np.random.default_rng(seed).shuffle(records)
        for record in records:
            yield record, self.read_game(record)

    def batches(self, split, batch_size, seed=None):
        rng = np.random.default_rng(seed)
        pending = []
        size = 0
        for record, game in self.games(split, seed):
            order = rng.permutation(len(game["x"])) if seed is not None else np.arange(len(game["x"]))
            for offset in range(0, len(order), batch_size):
                indices = order[offset:offset + batch_size]
                pending.append({k: v[indices] for k, v in game.items()})
                size += len(indices)
                if size >= batch_size:
                    combined = {k: np.concatenate([p[k] for p in pending]) for k in game}
                    yield {k: v[:batch_size] for k, v in combined.items()}
                    remainder = {k: v[batch_size:] for k, v in combined.items()}
                    size -= batch_size
                    pending = [remainder] if size else []
        if pending:
            yield {k: np.concatenate([p[k] for p in pending]) for k in pending[0]}

    def statistics(self):
        count = 0
        mean = np.zeros(len(self.features), dtype=np.float64)
        m2 = np.zeros_like(mean)
        action_counts = np.zeros(len(ACTIONS), dtype=np.int64)
        teacher_counts = Counter()
        for _, game in self.games("train"):
            x = game["x"].astype(np.float64)
            n = len(x)
            block_mean = x.mean(axis=0)
            delta = block_mean - mean
            total = count + n
            m2 += ((x - block_mean) ** 2).sum(axis=0) + delta ** 2 * count * n / total
            mean += delta * n / total
            count = total
            eligible = game["policy_ok"]
            action_counts += np.bincount(game["actions"][eligible], minlength=len(ACTIONS))
            teacher_counts.update(game["bots"][eligible].tolist())
        std = np.sqrt(m2 / count)
        std[std < 1e-6] = 1
        return {
            "mean": mean.tolist(), "std": std.tolist(), "train_rows": count,
            "action_counts": action_counts.tolist(), "teacher_counts": dict(teacher_counts),
        }
