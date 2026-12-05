"""Training CLI and metrics for Deepro's offline imitation experiments."""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import ACTIONS, ACTION_ENCODING, GameDataset, snapshot_dataset
from .model import (
    build_model, load_checkpoint, objectives, policy_weights, tensor_batch,
)

DEFAULTS = dict(
    policy_strategy="bc", value_target="win", auxiliary_weight=0.0,
    epochs=10, warmup_epochs=3, batch_size=512, learning_rate=0.0003,
    hidden_size=256, num_layers=2, seed=230, beta=1.0, weight_cap=10.0,
    architecture="mlp",
)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def atomic_save(path, checkpoint):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def update_metrics(accumulator, probabilities, outcomes, value_losses, policy_losses,
                   top1, top3, policy_mask, points_errors):
    accumulator["rows"] += len(outcomes)
    accumulator["value_loss_sum"] += float(value_losses.sum())
    accumulator["brier_sum"] += float(((probabilities - outcomes) ** 2).sum())
    clipped = np.clip(probabilities, 1e-7, 1 - 1e-7)
    accumulator["win_log_loss_sum"] += float(
        (-outcomes * np.log(clipped) - (1 - outcomes) * np.log(1 - clipped)).sum()
    )
    accumulator["policy_rows"] += int(policy_mask.sum())
    accumulator["policy_ce_sum"] += float(policy_losses[policy_mask].sum())
    accumulator["top1_sum"] += int(top1[policy_mask].sum())
    accumulator["top3_sum"] += int(top3[policy_mask].sum())
    accumulator["points_squared_error"] += float(points_errors.sum())
    bins = np.minimum((probabilities * 10).astype(int), 9)
    for index in range(10):
        selected = bins == index
        accumulator["bin_counts"][index] += int(selected.sum())
        accumulator["bin_predictions"][index] += float(probabilities[selected].sum())
        accumulator["bin_wins"][index] += float(outcomes[selected].sum())


def new_metrics():
    return dict(
        rows=0, value_loss_sum=0.0, brier_sum=0.0, win_log_loss_sum=0.0,
        policy_rows=0, policy_ce_sum=0.0, top1_sum=0, top3_sum=0,
        points_squared_error=0.0, bin_counts=[0] * 10,
        bin_predictions=[0.0] * 10, bin_wins=[0.0] * 10,
    )


def summarize_metrics(m, auxiliary):
    n, p = m["rows"], m["policy_rows"]
    result = {
        "rows": n, "policy_rows": p,
        "value_loss": m["value_loss_sum"] / n if n else None,
        "brier": m["brier_sum"] / n if n else None,
        "win_log_loss": m["win_log_loss_sum"] / n if n else None,
        "policy_ce": m["policy_ce_sum"] / p if p else None,
        "policy_top1": m["top1_sum"] / p if p else None,
        "policy_top3": m["top3_sum"] / p if p else None,
        "calibration": [
            dict(lower=i / 10, upper=(i + 1) / 10, count=count,
                 predicted=m["bin_predictions"][i] / count if count else None,
                 observed=m["bin_wins"][i] / count if count else None)
            for i, count in enumerate(m["bin_counts"])
        ],
    }
    if auxiliary:
        result["points_scaled_mse"] = m["points_squared_error"] / n if n else None
    return result


@torch.inference_mode()
def evaluate(model, dataset, split, batch_size, device):
    model.eval()
    aggregate = new_metrics()
    by_matchup = {}
    for raw in dataset.batches(split, batch_size):
        batch = tensor_batch(raw, device)
        output = model(batch["x"])
        y = (batch["returns"] + 1) / 2
        probabilities = model.win_probability(output["value"])
        value_losses = (
            F.binary_cross_entropy_with_logits(output["value"], y, reduction="none")
            if model.value_target == "win" else
            F.mse_loss(output["value"], batch["returns"], reduction="none")
        )
        ce = F.cross_entropy(output["logits"], batch["actions"], reduction="none")
        top = output["logits"].topk(3, dim=-1).indices
        points_errors = (
            (output["points"] - batch["points"]).square()
            if output["points"] is not None else torch.zeros_like(y)
        )
        arrays = [
            t.cpu().numpy() for t in (
                probabilities, y, value_losses, ce,
                top[:, 0] == batch["actions"],
                (top == batch["actions"][:, None]).any(-1),
                batch["policy_ok"], points_errors,
            )
        ]
        update_metrics(aggregate, *arrays)
        for matchup in np.unique(raw["matchups"]):
            selected = raw["matchups"] == matchup
            group = by_matchup.setdefault(str(matchup), new_metrics())
            update_metrics(group, *(a[selected] for a in arrays))
    result = summarize_metrics(aggregate, model.points is not None)
    result["by_matchup"] = {
        name: summarize_metrics(m, model.points is not None)
        for name, m in by_matchup.items()
    }
    return result


def train_epoch(model, dataset, optimizer, config, stats, baseline, epoch, warmup, device):
    model.train()
    totals = dict(policy=0.0, value=0.0, auxiliary=0.0)
    denominators = dict(policy=0, value=0, auxiliary=0)
    batches = 0
    for raw in dataset.batches("train", config["batch_size"], config["seed"] + epoch):
        batch = tensor_batch(raw, device)
        weights = policy_weights(
            config["policy_strategy"] if not warmup else "bc", batch, stats,
            baseline, config["beta"], config["weight_cap"],
        )
        optimizer.zero_grad(set_to_none=True)
        output = model(batch["x"])
        loss, parts = objectives(
            output, batch, weights, config["value_target"],
            config["auxiliary_weight"], policy_enabled=not warmup,
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss; no new checkpoint was saved.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        batches += 1
        for key, value in parts.items():
            n = int(batch["policy_ok"].sum()) if key == "policy" else len(batch["x"])
            if key == "policy" and warmup:
                n = 0
            totals[key] += float(value.detach()) * n
            denominators[key] += n
        if batches % 100 == 0:
            print(f"  epoch {epoch}: {batches} batches", flush=True)
    return {
        key: totals[key] / denominators[key] if denominators[key] else None
        for key in totals
    }


def choose_device(requested):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable. Install a CUDA build or use --device cpu.")
    return requested


def parser():
    p = argparse.ArgumentParser(
        description="Deepro: train policy/value networks from generated four-player Catan games."
    )
    p.add_argument("dataset_dir", type=Path)
    p.add_argument("--policy-strategy", choices=[
        "bc", "teacher_balanced", "action_balanced", "outcome_weighted", "advantage_weighted",
    ])
    p.add_argument("--value-target", choices=["win", "return"])
    p.add_argument("--architecture", choices=["mlp", "gnn", "cnn", "mlp_production"],
                   help="mlp (default): hidden layers over the feature vector. gnn: message passing "
                        "over the board graph (catangrip/imitation/gnn.py); --num-layers is "
                        "then the number of message-passing rounds. cnn: residual CNN over the "
                        "board tensor, --num-layers residual blocks of --hidden-size channels. "
                        "mlp_production: the MLP plus each node's production as inputs "
                        "(both in catangrip/imitation/cnn.py).")
    for name in ("epochs", "warmup_epochs", "batch_size", "hidden_size", "num_layers", "seed"):
        p.add_argument("--" + name.replace("_", "-"), type=int)
    for name in ("learning_rate", "auxiliary_weight", "beta", "weight_cap"):
        p.add_argument("--" + name.replace("_", "-"), type=float)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--cpu-threads", type=int, default=2,
                   help="Limit CPU contention with the running game generator.")
    p.add_argument("--out", type=Path)
    p.add_argument("--resume", type=Path, help="Resume last.pt at an epoch boundary.")
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--max-games-per-split", type=int, help="Bound a development/smoke experiment.")
    p.add_argument("--skip-test", action="store_true",
                   help="Reserve the test split for a later final experiment.")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    device = choose_device(args.device)
    if args.cpu_threads < 1:
        raise ValueError("--cpu-threads must be positive.")
    torch.set_num_threads(args.cpu_threads)
    root = args.dataset_dir.resolve()
    checkpoint = None
    if args.resume:
        model, checkpoint = load_checkpoint(args.resume, device)
        # Checkpoints from before these options: 2-layer MLPs.
        config = {"num_layers": 2, "architecture": "mlp", **checkpoint["config"]}
        for key in DEFAULTS:
            supplied = getattr(args, key)
            if supplied is not None:
                if key != "epochs" and supplied != config[key]:
                    raise ValueError(f"Cannot change --{key.replace('_', '-')} when resuming.")
                config[key] = supplied
        if args.out and args.out.resolve() != args.resume.resolve().parent:
            raise ValueError("Resume writes to the original run directory; omit --out.")
        if args.max_games_per_split is not None or args.allow_partial:
            raise ValueError("Resume already pins its dataset snapshot; omit snapshot flags.")
        snapshot = checkpoint["dataset_snapshot"]
        current_metadata = json.loads((root / "dataset.json").read_text(encoding="utf-8-sig"))
        if current_metadata != snapshot["metadata"]:
            raise ValueError("Resume dataset metadata differs from the saved snapshot.")
        out = args.resume.resolve().parent
        if (out / "test_metrics.json").exists():
            raise ValueError("This run already evaluated test data. Start a fresh experiment.")
        if not (out / "best.pt").exists() and checkpoint["best_score"] < math.inf:
            raise ValueError("The original best.pt must remain beside last.pt to resume.")
    else:
        config = {k: getattr(args, k) if getattr(args, k) is not None else v
                  for k, v in DEFAULTS.items()}
        snapshot = snapshot_dataset(root, args.allow_partial, args.max_games_per_split)
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out = args.out or Path(__file__).resolve().parents[2] / "runs" / (
            f"deepro_{config['policy_strategy']}_{config['value_target']}_{stamp}"
        )
        out = out.resolve()
    for name in ("epochs", "batch_size", "hidden_size", "num_layers"):
        if config[name] < 1:
            raise ValueError(f"{name} must be positive.")
    for name in ("learning_rate", "beta", "weight_cap"):
        if not math.isfinite(config[name]) or config[name] <= 0:
            raise ValueError(f"{name} must be finite and positive.")
    if config["weight_cap"] < 1 or config["warmup_epochs"] < 1:
        raise ValueError("weight_cap and warmup_epochs must be at least one.")
    if not math.isfinite(config["auxiliary_weight"]) or config["auxiliary_weight"] < 0:
        raise ValueError("auxiliary_weight must be finite and nonnegative.")
    if args.max_games_per_split is not None and args.max_games_per_split < 1:
        raise ValueError("--max-games-per-split must be positive.")
    dataset = GameDataset(root, snapshot)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
    # Epoch shuffles use independent seed+epoch generators; CPU RNG state is saved too.
    baseline = None
    warmup_count = config["warmup_epochs"] if config["policy_strategy"] == "advantage_weighted" else 0
    if checkpoint:
        stats = checkpoint["statistics"]
        if dataset.features != checkpoint["feature_columns"]:
            raise ValueError("Resume feature order differs from checkpoint.")
        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"]
        best_score = checkpoint["best_score"]
        if checkpoint["baseline"] is not None:
            baseline = copy.deepcopy(model)
            baseline.load_state_dict(checkpoint["baseline"])
            baseline.eval().requires_grad_(False)
        random.setstate(checkpoint["python_rng"])
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        if device == "cuda" and checkpoint["cuda_rng"]:
            torch.cuda.set_rng_state_all([s.cpu() for s in checkpoint["cuda_rng"]])
    else:
        print("Computing training-only normalization and demonstration frequencies...", flush=True)
        stats = dataset.statistics()
        model = build_model(config, stats, dataset.features).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
        start_epoch, best_score = 0, math.inf
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "dataset_snapshot.json", snapshot)
        write_json(out / "statistics.json", stats)
    total_epochs = warmup_count + config["epochs"]
    if start_epoch >= total_epochs:
        raise ValueError("No epochs remain; increase --epochs when resuming.")
    write_json(out / "config.json", {
        **config, "dataset_dir": str(root), "device": device,
        "torch_version": str(torch.__version__), "action_encoding": ACTION_ENCODING,
        "policy_metrics": "unmasked, expert rows only", "skip_test": args.skip_test,
    })
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,} ({config['architecture']})", flush=True)
    print(f"Deepro training | {device} | {len(dataset.records)} games | output: {out}", flush=True)
    print("Policy metrics are unmasked. Inference requires a legal-action mask.", flush=True)
    if snapshot["partial"]:
        print("PARTIAL DATASET: this experiment uses only the saved startup snapshot.", flush=True)
    write_json(out / "status.json", dict(status="running", epoch=start_epoch))
    try:
        for epoch in range(start_epoch + 1, total_epochs + 1):
            warmup = epoch <= warmup_count
            if not warmup and warmup_count and baseline is None:
                baseline = copy.deepcopy(model).eval().requires_grad_(False)
            began = time.monotonic()
            training = train_epoch(
                model, dataset, optimizer, config, stats, baseline, epoch, warmup, device
            )
            validation = evaluate(model, dataset, "val", config["batch_size"], device)
            score = validation["policy_ce"] + validation["value_loss"]
            is_best = not warmup and score < best_score
            if is_best:
                best_score = score
            payload = dict(
                format_version=1, model=model.state_dict(), optimizer=optimizer.state_dict(),
                baseline=baseline.state_dict() if baseline is not None else None,
                config=config, statistics=stats, dataset_snapshot=snapshot,
                feature_columns=dataset.features, action_encoding=ACTION_ENCODING,
                action_vocabulary=[repr(a) for a in ACTIONS],
                epoch=epoch, best_score=best_score, python_rng=random.getstate(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if device == "cuda" else [],
            )
            if is_best:
                atomic_save(out / "best.pt", payload)
            atomic_save(out / "last.pt", payload)
            metric = dict(
                epoch=epoch, phase="value_warmup" if warmup else "joint",
                seconds=time.monotonic() - began, train=training,
                val=validation, selection_score=score,
            )
            with (out / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(metric, allow_nan=False) + "\n")
            print(
                f"Epoch {epoch}/{total_epochs} ({metric['phase']}) | "
                f"val policy CE {validation['policy_ce']:.4f} | "
                f"top1 {validation['policy_top1']:.3f} | "
                f"Brier {validation['brier']:.4f} | {metric['seconds']:.1f}s",
                flush=True,
            )
        if not args.skip_test and any(r["split"] == "test" for r in dataset.records):
            best_model, _ = load_checkpoint(out / "best.pt", device)
            test = evaluate(best_model, dataset, "test", config["batch_size"], device)
            write_json(out / "test_metrics.json", test)
            print(f"Test Brier: {test['brier']:.4f}", flush=True)
        else:
            print("Test evaluation skipped (requested or no test games in snapshot).", flush=True)
        write_json(out / "status.json", dict(status="complete", epoch=total_epochs))
    except (Exception, KeyboardInterrupt) as error:
        write_json(out / "status.json", dict(
            status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            error=str(error), resume="Use --resume last.pt to restart after the last saved epoch.",
        ))
        raise
    print(f"Saved best.pt, last.pt, and metrics in {out}", flush=True)
    return out
