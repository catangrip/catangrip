"""Value-only training from an imitation checkpoint, on value data from every player's view.

    python scripts/train/train_value.py data/raw/value_v1 --init models/gnn_imitation/best.pt \\
        --out runs/value_gnn_v1 --epochs 4 --device cuda

The whole network starts from --init and is trained on the value loss alone (binary
cross-entropy on "this player won"). Its policy head is left to drift: search reads the policy
from the original checkpoint and the value from this one (LA:<policy>:<prior>:<value>).

The output folder gets checkpoints in the trainer's format (catangrip.imitation.model.
load_checkpoint reads them; config, statistics and feature columns are --init's):
best.pt (lowest validation loss), last.pt (with the optimizer, for resuming), metrics.jsonl,
status.json, and test_metrics.json at the end. Rerunning the same command resumes from last.pt
after its last finished epoch; raise --epochs to train further.

Validation and test report the loss and Brier score on all rows, and separately on rows where
the encoded player is to move and where it isn't (the positions search scores after END_TURN).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from catangrip.imitation.model import load_checkpoint
from catangrip.value.data import ValueDataset


def choose_device(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


@torch.no_grad()
def evaluate(model, dataset, split, batch_size, device):
    model.eval()
    sums = {g: np.zeros(3) for g in ("all", "to_move", "not_to_move")}  # rows, log loss, Brier
    for batch in dataset.batches(split, batch_size):
        x = torch.as_tensor(batch["x"], device=device)
        y = torch.as_tensor(batch["won"], dtype=torch.float32, device=device)
        logit = model(x)["value"]
        loss = F.binary_cross_entropy_with_logits(logit, y, reduction="none").cpu().numpy()
        brier = ((logit.sigmoid() - y) ** 2).cpu().numpy()
        for group, mask in (("all", np.ones_like(batch["to_move"])), ("to_move", batch["to_move"]),
                            ("not_to_move", ~batch["to_move"])):
            sums[group] += [mask.sum(), loss[mask].sum(), brier[mask].sum()]
    return {g: {"rows": int(s[0]), "log_loss": float(s[1] / max(s[0], 1)),
                "brier": float(s[2] / max(s[0], 1))}
            for g, s in sums.items()}


def save(path, checkpoint):
    tmp = path.with_suffix(".tmp")
    torch.save(checkpoint, tmp)
    tmp.replace(path)


def parser():
    p = argparse.ArgumentParser(description="Value-only training from an imitation checkpoint.")
    p.add_argument("dataset_dir", type=Path)
    p.add_argument("--init", type=Path, required=True, help="imitation checkpoint to start from")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--seed", type=int, default=230)
    p.add_argument("--matchups", nargs="+", help="train on these matchups only (default: all)")
    p.add_argument("--max-games-per-split", type=int, help="for quick tests")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--skip-test", action="store_true")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    torch.set_num_threads(args.cpu_threads)
    device = choose_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    settings = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
                if k not in ("device", "cpu_threads", "epochs", "skip_test")}

    model, init = load_checkpoint(args.init, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    start_epoch, best = 1, None
    last_path = args.out / "last.pt"
    if last_path.exists():
        last = torch.load(last_path, map_location=device, weights_only=True)
        if last["value_training"]["settings"] != settings:
            raise SystemExit(f"{last_path} was made with different settings; use a new --out")
        model.load_state_dict(last["model"])
        optimizer.load_state_dict(last["optimizer"])
        start_epoch, best = last["value_training"]["epoch"] + 1, last["value_training"]["best"]
        print(f"resuming after epoch {start_epoch - 1}", flush=True)
    if (args.out / "test_metrics.json").exists():
        raise SystemExit(f"{args.out} is finished (test_metrics.json exists); use a new --out")

    dataset = ValueDataset(args.dataset_dir, args.matchups, args.max_games_per_split)
    for split in ("train", "val") + (() if args.skip_test else ("test",)):
        if not dataset.splits[split]:
            raise SystemExit(f"no finished {split} games in {args.dataset_dir}")
    print(f"value training | {device} | games train/val/test "
          f"{[len(dataset.splits[s]) for s in ('train', 'val', 'test')]} | from {args.init}",
          flush=True)

    def checkpoint(epoch, metrics, with_optimizer):
        keep = ("format_version", "config", "statistics", "feature_columns", "action_encoding",
                "action_vocabulary")
        c = {k: init[k] for k in keep if k in init}
        c["model"] = model.state_dict()
        c["value_training"] = {"settings": settings, "epoch": epoch, "best": best,
                               "val": metrics}
        if with_optimizer:
            c["optimizer"] = optimizer.state_dict()
        return c

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        began, total, rows = time.time(), 0.0, 0
        for batch in dataset.batches("train", args.batch_size, seed=args.seed + epoch):
            x = torch.as_tensor(batch["x"], device=device)
            y = torch.as_tensor(batch["won"], dtype=torch.float32, device=device)
            loss = F.binary_cross_entropy_with_logits(model(x)["value"], y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += loss.item() * len(y)
            rows += len(y)
        val = evaluate(model, dataset, "val", args.batch_size * 4, device)
        record = {"epoch": epoch, "seconds": round(time.time() - began, 1),
                  "train_log_loss": total / max(rows, 1), "train_rows": rows, "val": val}
        with open(args.out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        if best is None or val["all"]["log_loss"] < best:
            best = float(val["all"]["log_loss"])
            save(args.out / "best.pt", checkpoint(epoch, val, with_optimizer=False))
        save(last_path, checkpoint(epoch, val, with_optimizer=True))
        (args.out / "status.json").write_text(json.dumps({"epoch": epoch, "status": "running"}))
        print(f"Epoch {epoch}/{args.epochs} {record['seconds']}s | train {record['train_log_loss']:.4f}"
              f" | val {val['all']['log_loss']:.4f} (to move {val['to_move']['log_loss']:.4f},"
              f" not {val['not_to_move']['log_loss']:.4f}) brier {val['all']['brier']:.4f}",
              flush=True)

    if not args.skip_test:
        best_model, _ = load_checkpoint(args.out / "best.pt", device=device)
        test = evaluate(best_model, dataset, "test", args.batch_size * 4, device)
        # Also the starting checkpoint on the same rows, for comparison.
        test_init = evaluate(load_checkpoint(args.init, device=device)[0], dataset, "test",
                             args.batch_size * 4, device)
        (args.out / "test_metrics.json").write_text(
            json.dumps({"best": test, "init": test_init}, indent=2) + "\n")
        print(f"Test: best {test['all']['log_loss']:.4f} vs init {test_init['all']['log_loss']:.4f}"
              f" (not to move: {test['not_to_move']['log_loss']:.4f} vs "
              f"{test_init['not_to_move']['log_loss']:.4f})", flush=True)
        (args.out / "status.json").write_text(json.dumps({"epoch": args.epochs, "status": "complete"}))


if __name__ == "__main__":
    main()
