# Models

The four networks behind the paper's main table, in training order. Each is a policy/value network
over the board graph (a GNN, 376k parameters) that reads the 1,002 state features
(`catangrip/encoding/v1.py`) and scores the 370 moves (`catangrip/encoding/actions.py`).

| Folder | What it is | Starts from | Win rate vs 3x `F` / 3x `AB`, alone* |
|---|---|---|---|
| [`gnn_imitation/`](gnn_imitation/) | Imitation of Catanatron's `ValueFunctionPlayer` (`F`) on 40,000 games | random weights | 23.2% / 17.4% |
| [`ppo_run_a/`](ppo_run_a/) | PPO stage 1: 2M steps, KL anchor β = 0.03, lr 1e-4 | `gnn_imitation` | 28.4% / – |
| [`ppo_v3/`](ppo_v3/) | PPO stage 2 (V3): 2M steps, β = 0.01, lr 2e-4, training seed 0. **The final agent's network** | `ppo_run_a` | 41.2% / 28.2% |
| [`ppo_v3_seed1/`](ppo_v3_seed1/) | The same recipe with training seed 1 | `ppo_run_a` | 34.8% / 26.3% |

\*Each network playing its most likely move (`IL:`), 1,600 games per cell on seed 235, from
`results/final_table/`, `results/v3_seed1/` and `results/training_curve/` (run A). 25% is even
strength in a 4-player game. The final agent adds turn search on top of `ppo_v3`:
`TS:models/ppo_v3/policy.pt:0.25:8:3` wins **45.1% vs 3x `F` and 38.8% vs 3x `AB`**.

## Playing a model

Every checkpoint plays through the evaluation harness under a bot code:

| Code | Player |
|---|---|
| `IL:<checkpoint>` | the network's most likely legal move |
| `LA:<checkpoint>:<prior>` | one-move lookahead: value after each move + prior × log policy (we use 0.25) |
| `TS:<checkpoint>:<prior>:<k>:<depth>` | turn search: the k best moves by `LA`'s score, each followed to the end of our turn (we use 0.25:8:3) |

```bash
python scripts/evaluate/evaluate.py --candidates TS:models/ppo_v3/policy.pt:0.25:8:3 --opponents F --games 100
```

In Python, `catangrip.imitation.model.load_checkpoint(path)` returns `(model, checkpoint)`.

## File format

Each `.pt` file is a `torch.save` dictionary: `model` (the state dict), `config` (architecture and
training settings), `statistics` (feature means and standard deviations used for normalization),
`feature_columns`, `action_encoding` and `action_vocabulary`. The loader checks the last three against
the code, so a checkpoint can't silently be read with different features or move order. The PPO
files also have a `ppo` entry with the checkpoint they started from and the steps trained.
`gnn_imitation/best.pt` additionally holds the optimizer state and the dataset snapshot (the list of
games and their split), which is why it's larger.
