"""Focused tests for Deepro's data, weighting, inference, and checkpoint contract."""
import gzip
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from catangrip.imitation.data import (
    ACTIONS, ACTION_INDEX, ACTION_ENCODING, COLORS, GameDataset,
    relative_action, snapshot_dataset,
)
from catangrip.imitation.model import (
    PolicyValueNet, decode_action, legal_mask_for_game, load_checkpoint,
    objectives, policy_weights, predict, tensor_batch,
)
from catangrip.imitation.train import evaluate, main
from catanatron import Color, Game, RandomPlayer
from catanatron.models.enums import ActionType


@pytest.fixture
def raw_dataset(tmp_path):
    config = dict(
        name="fixture", game=dict(map_type="BASE", vps_to_win=10),
        matchups=[
            dict(name="expert", games=3, players=["AB"] * 4),
            dict(name="weak", games=3, players=["R"] * 4),
        ],
    )
    (tmp_path / "dataset.json").write_text(json.dumps(dict(config=config)), encoding="utf-8")
    records = []
    robber = next(
        i for i, (kind, value) in enumerate(ACTIONS)
        if kind == ActionType.MOVE_ROBBER and value[1] == Color.BLUE
    )
    seating = ["WHITE", "BLUE", "RED", "ORANGE"]
    for matchup in ("expert", "weak"):
        for i, split in enumerate(("train", "val", "test")):
            game_id = f"{matchup}_{i:06d}"
            record = dict(
                game_id=game_id, matchup=matchup, split=split, status="finished",
                use_for=["policy", "value"] if matchup == "expert" else ["value"],
                seating=["AB"] * 4 if matchup == "expert" else ["R"] * 4,
                final_vps=[10, 5, 7, 3],
            )
            records.append(record)
            folder = tmp_path / matchup
            (folder / "parquet").mkdir(parents=True, exist_ok=True)
            (folder / "json").mkdir(exist_ok=True)
            table = pa.table({
                "F_a": [1.0, 2.0], "F_b": [float(i * 1000), float(i * 1000 + 2)],
                "ACTION": [float(robber), float(robber)], "RETURN": [1.0, -1.0],
            })
            pq.write_table(table, folder / "parquet" / (game_id + ".parquet"))
            with gzip.open(folder / "json" / (game_id + ".json.gz"), "wt") as stream:
                json.dump(dict(colors=seating, action_records=[
                    [[seating[0], "MOVE_ROBBER", None], None],
                    [[seating[2], "MOVE_ROBBER", None], None],
                ]), stream)
    (tmp_path / "manifest.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    return tmp_path


def test_snapshot_preserves_splits_and_training_only_normalization(raw_dataset):
    snapshot = snapshot_dataset(raw_dataset)
    dataset = GameDataset(raw_dataset, snapshot)
    stats = dataset.statistics()
    assert stats["mean"] == pytest.approx([1.5, 1.0])
    assert stats["train_rows"] == 4
    assert stats["teacher_counts"] == {"AB": 2}
    assert sum(stats["action_counts"]) == 2
    assert {r["split"] for r in snapshot["records"]} == {"train", "val", "test"}
    batches = list(dataset.batches("train", 3, seed=7))
    assert [len(b["x"]) for b in batches] == [3, 1]
    assert sum(int(b["policy_ok"].sum()) for b in batches) == 2


def test_partial_and_duplicate_records_are_not_silently_used(raw_dataset):
    path = raw_dataset / "manifest.jsonl"
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(lines[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete"):
        snapshot_dataset(raw_dataset)
    partial = snapshot_dataset(raw_dataset, allow_partial=True)
    assert partial["partial"]
    path.write_text("".join(lines) + lines[0], encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        snapshot_dataset(raw_dataset, allow_partial=True)


def test_color_dependent_actions_round_trip_for_every_seat():
    seating = ["WHITE", "ORANGE", "RED", "BLUE"]
    for actor_seat in range(4):
        for index in range(len(ACTIONS)):
            relative = relative_action(index, seating, actor_seat)
            assert relative_action(relative, seating, actor_seat, inverse=True) == index
    kind, value = next(a for a in ACTIONS if a[0] == ActionType.MOVE_ROBBER and a[1][1] == Color.BLUE)
    absolute = ACTION_INDEX[(kind, value)]
    relative = relative_action(absolute, seating, 2)
    assert ACTIONS[relative][1][1] == COLORS[1]


def test_weak_games_do_not_update_policy_head_but_do_update_value(raw_dataset):
    dataset = GameDataset(raw_dataset, snapshot_dataset(raw_dataset))
    weak = next(r for r in dataset.records if r["matchup"] == "weak")
    batch = tensor_batch(dataset.read_game(weak), "cpu")
    model = PolicyValueNet([0, 0], [1, 1], hidden_size=8)
    loss, parts = objectives(model(batch["x"]), batch, torch.ones(2), "win")
    loss.backward()
    assert float(parts["policy"].detach()) == 0
    assert model.policy.weight.grad.abs().sum() == 0
    assert model.value.weight.grad.abs().sum() > 0


def test_weighting_and_signed_value_conversion():
    batch = dict(
        x=torch.zeros(3, 2), actions=torch.tensor([0, 0, 1]),
        returns=torch.tensor([1.0, -1.0, 1.0]), bots=np.array(["AB", "AB", "F"]),
        policy_ok=torch.tensor([True, True, True]),
    )
    stats = dict(teacher_counts={"AB": 2, "F": 1}, action_counts=[2, 1])
    assert policy_weights("bc", batch, stats).tolist() == [1, 1, 1]
    assert policy_weights("teacher_balanced", batch, stats).tolist() == pytest.approx([0.75, 0.75, 1.5])
    action = policy_weights("action_balanced", batch, stats)
    assert action[2] / action[0] == pytest.approx(np.sqrt(2))
    assert policy_weights("outcome_weighted", batch, stats).tolist() == [2, 1, 2]
    baseline = PolicyValueNet([0, 0], [1, 1], hidden_size=8)
    for parameter in baseline.parameters():
        parameter.data.zero_()
    weights = policy_weights("advantage_weighted", batch, stats, baseline)
    assert weights.tolist() == pytest.approx(np.exp([1, -1, 1]).tolist())
    capped = policy_weights("advantage_weighted", batch, stats, baseline, beta=0.001)
    assert torch.isfinite(capped).all()
    assert capped.max() <= 10


def test_metrics_do_not_report_weak_moves_as_expert_accuracy(raw_dataset):
    dataset = GameDataset(raw_dataset, snapshot_dataset(raw_dataset))
    stats = dataset.statistics()
    model = PolicyValueNet(stats["mean"], stats["std"], hidden_size=8, auxiliary=True)
    result = evaluate(model, dataset, "val", 3, "cpu")
    assert result["rows"] == 4
    assert result["policy_rows"] == 2
    assert result["by_matchup"]["weak"]["policy_ce"] is None
    assert sum(b["count"] for b in result["calibration"]) == 4
    assert 0 <= result["brier"] <= 1


def test_live_inference_masks_and_decodes_legal_actions():
    model = PolicyValueNet([0, 0], [1, 1], hidden_size=8)
    game = Game([RandomPlayer(c) for c in COLORS], seed=230)
    color = game.playable_actions[0].color
    mask = legal_mask_for_game(game, color)
    probabilities, value = predict(model, [0, 0], mask)
    assert probabilities.sum() == pytest.approx(1)
    assert np.all(probabilities[~mask] == 0)
    assert decode_action(int(probabilities.argmax()), game, color) in game.playable_actions
    assert 0 <= value <= 1
    with pytest.raises(ValueError, match="legal"):
        predict(model, [0, 0], np.zeros(len(ACTIONS), dtype=bool))


def test_training_and_epoch_resume_checkpoint_round_trip(raw_dataset, tmp_path):
    # End-to-end test: a warm-up baseline must survive an epoch-boundary resume.
    out = tmp_path / "experiment"
    main([
        str(raw_dataset), "--out", str(out), "--device", "cpu",
        "--hidden-size", "8", "--epochs", "1", "--warmup-epochs", "1",
        "--policy-strategy", "advantage_weighted", "--value-target", "return",
        "--auxiliary-weight", "0.1", "--batch-size", "3", "--skip-test",
    ])
    model, saved = load_checkpoint(out / "last.pt")
    assert saved["epoch"] == 2
    assert saved["baseline"] is not None
    assert saved["action_encoding"] == ACTION_ENCODING
    prediction = model(torch.zeros(1, 2))["value"].detach().clone()
    model2, _ = load_checkpoint(out / "last.pt")
    assert torch.equal(prediction, model2(torch.zeros(1, 2))["value"])
    main([
        str(raw_dataset), "--resume", str(out / "last.pt"),
        "--device", "cpu", "--epochs", "2",
    ])
    _, resumed = load_checkpoint(out / "last.pt")
    assert resumed["epoch"] == 3
    assert (out / "test_metrics.json").is_file()
    assert json.loads((out / "status.json").read_text())["status"] == "complete"
    with pytest.raises(ValueError, match="already evaluated"):
        main([str(raw_dataset), "--resume", str(out / "last.pt"), "--epochs", "3"])


@pytest.mark.parametrize("strategy", [
    "bc", "teacher_balanced", "action_balanced", "outcome_weighted", "advantage_weighted",
])
@pytest.mark.parametrize("target", ["win", "return"])
def test_all_strategy_and_value_combinations_have_finite_gradients(raw_dataset, strategy, target):
    dataset = GameDataset(raw_dataset, snapshot_dataset(raw_dataset))
    stats = dataset.statistics()
    batch = tensor_batch(next(dataset.batches("train", 4)), "cpu")
    model = PolicyValueNet(stats["mean"], stats["std"], hidden_size=8,
                           value_target=target, auxiliary=True)
    baseline = PolicyValueNet(stats["mean"], stats["std"], hidden_size=8,
                              value_target=target).eval()
    weights = policy_weights(strategy, batch, stats, baseline)
    loss, _ = objectives(model(batch["x"]), batch, weights, target, 0.1)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_advantage_weighting_does_not_underflow_for_all_losing_batch():
    batch = dict(
        x=torch.zeros(2, 2), returns=-torch.ones(2),
        policy_ok=torch.ones(2, dtype=torch.bool),
    )
    baseline = PolicyValueNet([0, 0], [1, 1], hidden_size=8).eval()
    weights = policy_weights("advantage_weighted", batch, {}, baseline, beta=0.0001)
    assert weights.min() > 0


def test_resumed_training_matches_uninterrupted_training(raw_dataset, tmp_path):
    common = [
        str(raw_dataset), "--device", "cpu", "--hidden-size", "8",
        "--batch-size", "3", "--skip-test",
    ]
    full = tmp_path / "full_run"
    resumed = tmp_path / "resumed_run"
    main(common + ["--out", str(full), "--epochs", "2"])
    main(common + ["--out", str(resumed), "--epochs", "1"])
    main([str(raw_dataset), "--device", "cpu", "--resume",
          str(resumed / "last.pt"), "--epochs", "2", "--skip-test"])
    _, a = load_checkpoint(full / "last.pt")
    _, b = load_checkpoint(resumed / "last.pt")
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])


def test_deeper_network_trains_resumes_and_loads(raw_dataset, tmp_path):
    out = tmp_path / "deep"
    common = ["--device", "cpu", "--hidden-size", "8", "--batch-size", "3", "--skip-test"]
    main([str(raw_dataset), "--out", str(out), "--num-layers", "3", "--epochs", "1", *common])
    model, saved = load_checkpoint(out / "last.pt")
    assert saved["config"]["num_layers"] == 3
    assert sum(isinstance(m, torch.nn.Linear) for m in model.encoder) == 3
    main([str(raw_dataset), "--resume", str(out / "last.pt"), "--epochs", "2", "--device", "cpu", "--skip-test"])
    _, resumed = load_checkpoint(out / "last.pt")
    assert resumed["epoch"] == 2 and resumed["config"]["num_layers"] == 3
    with pytest.raises(ValueError, match="Cannot change --num-layers"):
        main([str(raw_dataset), "--resume", str(out / "last.pt"), "--epochs", "3",
              "--num-layers", "2", "--device", "cpu", "--skip-test"])

