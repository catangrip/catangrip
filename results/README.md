# Results

The raw records behind every number in the paper. Nothing here is edited by hand: each folder is the
output of `scripts/evaluate/evaluate.py` (a `summary.csv` with one row per candidate and opponent, a
`matrix.md` table, and, where we kept them, every game in `games.tar.gz`, one JSON line per game).

| Folder | What | Paper |
|---|---|---|
| `final_table/` | Every stage of the agent and both built-in reference bots, vs 3x `F` and 3x `AB`, 1,600 games per cell, seed 235 | Table 1, Figure 2 (appendix) |
| `v3_seed1/` | The same for the second PPO training seed | Table 1, seed-1 columns |
| `training_curve/` | Checkpoints saved during PPO, each alone vs 3x `F`, 1,600 games each, seed 235 | Figure 1, right |
| `table_sweep/` | The final agent and `LA`, `F` and `AB` from the same seat at all 35 tables of three built-in bots (`strong_tables.csv`: the 25 with an `F` or `AB`, 600 games each) | Figure 1, left |
| `development/` | The development experiments: imitation, search settings, and PPO variants | Table 2 |

## Reading the records

- `candidate` is the player as it was evaluated, e.g. `TS:<checkpoint>:0.25:8:3`. The checkpoint
  paths are the ones used at the time (`/opt/ml/...` on the training machine, or `runs/...`); the
  published files are in `models/`: `.../gnn_il_f4_v2_128x4/best.pt` is `models/gnn_imitation/best.pt`,
  `.../A/policy.pt` is `models/ppo_run_a/`, `.../V3/policy.pt` is `models/ppo_v3/`, and
  `.../V3s1/policy.pt` is `models/ppo_v3_seed1/`.
- `opponent` is the table: `F` means three `F` bots; `R+F+AB` one of each.
- `win_rate`, `ci_low`, `ci_high`: the win rate with its 95% Wilson interval. 25% is even strength
  against three copies of one bot.

## Replaying a game exactly

The harness seeds each game from the base seed, the candidate's name and the game's index. So a fresh
`evaluate.py` run with the published model paths plays *different* games from these (its results match
within the confidence intervals). The recorded games, though, can be replayed move for move from their
`seed`:

```python
import json, tarfile
import catangrip.evaluation  # registers IL, LA and TS
from catangrip.evaluation.harness import play_game

games = tarfile.open("results/final_table/games.tar.gz")
record = json.loads(games.extractfile("IL-opt-ml-input-data-dataset-V3-policy-pt_vs_3xF.jsonl").readline())
replay = play_game("IL:models/ppo_v3/policy.pt", record["opponent"], record["seed"])
assert replay["won"] == record["won"] and replay["final_vps"] == record["final_vps"]
```

Use Python 3.12 or newer (games aren't reproducible from their seeds on 3.11).
