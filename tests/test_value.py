"""Tests for catangrip/value (all-view value data and value-only training) and for search with a
separate value checkpoint. Run with: pytest tests/test_value.py
"""

import json
import os
import random

import numpy as np
import pytest
import torch
from catanatron import Color, Game
from catanatron.models.map import build_map
from catanatron.players import REGISTRY

from catangrip.encoding import v1
from catangrip.imitation.model import load_checkpoint
from catangrip.search.lookahead import _model, move_scores
from catangrip.search import turn_search  # noqa: F401  registers "TS"
from catangrip.value import train
from catangrip.value.data import ValueDataset, ValueRecorder, load_value_rows, save_value_rows
from conftest import tiny_checkpoint

COLORS = tuple(Color)


def play_recorded(seed, fraction=0.5):
    random.seed(seed)
    np.random.seed(seed)
    game = Game([REGISTRY.build("R", c) for c in COLORS], seed=seed, catan_map=build_map("BASE"))
    recorder = ValueRecorder(COLORS, fraction, seed)
    game.play(accumulators=[recorder])
    return game, recorder


def test_recorder_gives_four_views_per_sampled_position():
    game, recorder = play_recorded(1)
    rows = recorder.rows(game.winning_color())
    n = len(rows["won"])
    assert n > 0 and n % 4 == 0 and rows["x"].shape == (n, v1.NUM_FEATURES)
    assert rows["x"].dtype == np.float16
    # Each sampled position: 4 rows with the same ply, exactly one player to move,
    # exactly one winner (the game finished).
    for start in range(0, n, 4):
        assert len(set(rows["ply"][start:start + 4])) == 1
        assert rows["to_move"][start:start + 4].sum() == 1
        assert rows["won"][start:start + 4].sum() == (game.winning_color() is not None)
    # About half the positions (fraction 0.5), in order.
    assert 0.3 < (n // 4) / recorder.count < 0.7
    assert (np.diff(rows["ply"]) >= 0).all()


def test_recorder_matches_live_features_and_doesnt_change_the_game():
    """Rows are v1.features() of the position from each view, and recording uses its own RNG,
    so a recorded game plays out exactly as an unrecorded one."""
    seed = 5
    game, recorder = play_recorded(seed, fraction=1.0)
    random.seed(seed)
    np.random.seed(seed)
    plain = Game([REGISTRY.build("R", c) for c in COLORS], seed=seed, catan_map=build_map("BASE"))
    plain.play()
    assert plain.state.action_records == game.state.action_records
    # Spot-check the first position (before any action): view 0 is RED's.
    random.seed(seed)
    np.random.seed(seed)
    initial = Game([REGISTRY.build("R", c) for c in COLORS], seed=seed, catan_map=build_map("BASE"))
    rows = recorder.rows(game.winning_color())
    for view, color in enumerate(COLORS):
        expected = v1.features(initial, color).astype(np.float16)
        np.testing.assert_array_equal(rows["x"][view], expected)


def make_dataset(root, games=12):
    """A tiny value dataset in generate_dataset.py's layout."""
    root.mkdir(parents=True)
    (root / "dataset.json").write_text(json.dumps({"config": {"value_sample": 0.5}}))
    with open(root / "manifest.jsonl", "w") as manifest:
        for i in range(games):
            game, recorder = play_recorded(100 + i)
            game_id = f"m_{i:06d}"
            split = ["train", "train", "val", "test"][i % 4]
            save_value_rows(root / "m" / "value" / f"{game_id}.npz",
                            recorder.rows(game.winning_color()))
            manifest.write(json.dumps({"game_id": game_id, "matchup": "m", "split": split,
                                       "status": "finished"}) + "\n")
    return root


def test_dataset_round_trip_and_batches(tmp_path):
    root = make_dataset(tmp_path / "d")
    ds = ValueDataset(root)
    assert [len(ds.splits[s]) for s in ("train", "val", "test")] == [6, 3, 3]
    expected = sum(len(load_value_rows(ds.path(r))["won"]) for r in ds.splits["train"])
    batches = list(ds.batches("train", 64, seed=1))
    assert sum(len(b["won"]) for b in batches) == expected
    assert batches[0]["x"].dtype == np.float32 and batches[0]["x"].shape[1] == v1.NUM_FEATURES


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return os.path.relpath(tiny_checkpoint(tmp_path_factory.mktemp("ckpt") / "tiny.pt"))


def test_training_writes_loadable_checkpoints_and_resumes(tmp_path, checkpoint):
    root = make_dataset(tmp_path / "d")
    out = tmp_path / "out"
    base = [str(root), "--init", checkpoint, "--out", str(out), "--device", "cpu",
            "--batch-size", "64"]
    train.main(base + ["--epochs", "1", "--skip-test"])
    assert (out / "best.pt").exists() and (out / "last.pt").exists()
    train.main(base + ["--epochs", "2"])  # resumes after epoch 1
    metrics = [json.loads(l) for l in open(out / "metrics.jsonl")]
    assert [m["epoch"] for m in metrics] == [1, 2]
    test = json.loads((out / "test_metrics.json").read_text())
    assert test["best"]["all"]["rows"] == test["best"]["to_move"]["rows"] * 4
    model, saved = load_checkpoint(out / "best.pt")  # the usual loader reads it
    assert saved["config"] == torch.load(checkpoint, weights_only=True)["config"]
    with pytest.raises(SystemExit):  # finished: won't train again into the same folder
        train.main(base + ["--epochs", "3"])


def test_training_lowers_the_value_loss_on_its_training_games(tmp_path, checkpoint):
    root = make_dataset(tmp_path / "d", games=16)
    out = tmp_path / "out"
    train.main([str(root), "--init", checkpoint, "--out", str(out), "--device", "cpu",
                "--batch-size", "32", "--epochs", "4", "--lr", "1e-3", "--skip-test"])
    ds = ValueDataset(root)
    trained, _ = load_checkpoint(out / "last.pt")
    start, _ = load_checkpoint(checkpoint)
    after = train.evaluate(trained, ds, "train", 256, "cpu")["all"]["log_loss"]
    before = train.evaluate(start, ds, "train", 256, "cpu")["all"]["log_loss"]
    assert after < before


def test_LA_with_a_value_checkpoint_uses_its_value(tmp_path, checkpoint):
    other = os.path.relpath(tiny_checkpoint(tmp_path / "other.pt"))  # different random weights
    torch.manual_seed(1)
    random.seed(2)
    np.random.seed(2)
    player = REGISTRY.build(f"LA:{checkpoint}:0.25:{other}", Color.RED)
    assert player.params.value == other
    game = Game([player, *[REGISTRY.build("R", c) for c in COLORS[1:]]], seed=2,
                catan_map=build_map("BASE"))
    while not (game.state.current_color() == Color.RED and len(game.playable_actions) > 1):
        game.play_tick()
    actions = list(game.playable_actions)
    state = game.state.random.getstate(), random.getstate()

    def scores(**kw):
        game.state.random.setstate(state[0])
        random.setstate(state[1])
        return move_scores(_model(checkpoint), game, Color.RED, actions, 0.25, **kw)

    mixed = scores(value_model=_model(other))
    own = scores()
    assert not np.allclose(mixed, own)
    ts = REGISTRY.build(f"TS:{checkpoint}:0.25:3:2:{other}", Color.RED)
    assert ts.params.value == other
