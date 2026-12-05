# Final results

This is the paper's main results table: every stage of the agent (imitation, PPO, search) measured on one fresh seed against 3x `F` and 3x `AB`, plus a second PPO training seed. Sections: the questions and answers, the setup, the results with comparisons, the second-seed training run, run time, and how to reproduce the table.

*Erik Kizior.* Runs: 2026-11-30/12-01.

**Questions.**
1. How much do imitation, PPO and search each add, measured on the same fresh games against both strong bots?
2. Does Ben's round 2 recipe (V3: PPO with KL 0.01, lr 2e-4, from run A) repeat with another training seed?

**Answers.**
- **Each stage adds, against both bots.** Against 3x `AB`: imitation alone wins 17.4%, PPO alone 28.2%, PPO + turn search 38.8%.
- **PPO is the biggest single step.** Alone, the network goes from 23.2% to 41.2% vs 3x `F` (z = 10.9), and from 17.4% to 28.2% vs 3x `AB` (z = 7.3).
- **The V3 recipe repeats with search, but the network alone varies by training seed.** With `TS`, seed 1 wins 46.2% vs `F` and 34.9% vs `AB`, against seed 0's 45.1% and 38.8%. Alone, seed 1 wins 34.8% vs `F`, against seed 0's 41.2% (z = 3.7).
- **`AB` is stronger than `F`, not tied with it.** `AB` wins 34.0% (31.7-36.4%) against 3x `F` (z = 8.3 against 25%), and `F` wins 15.2% against 3x `AB`. The 200-game baseline in [`evaluation.md`](evaluation.md) called them tied. Round 3's table sweep ([`reinforcement_learning.md`](reinforcement_learning.md)) agrees with the new number: `AB` in the same seat won 34.8% at 3x `F`.

## Setup

- **Opponents:** 3x `F` and 3x `AB`. Seed 235 is new: no earlier run used it. 1,600 games per cell, fixed before any game. Python 3.12.10, random boards, shuffled seats.
- **Models:**
  - `GNN`: `models/gnn_imitation/best.pt` (imitation of `F`, `il_f4_v2`), published as `models/gnn_imitation/best.pt`.
  - `V3`: Ben's round 2 final policy (`R2/V3/policy.pt`, [`reinforcement_learning.md`](reinforcement_learning.md)), published as `models/ppo_v3/policy.pt`.
  - `V3 seed 1`: new, below; published as `models/ppo_v3_seed1/policy.pt`.
- **Search:** `LA:<ckpt>:0.25` (one move; value + 0.25 log policy) and `TS:<ckpt>:0.25:8:3` (rest of the turn, top 8 moves, depth 3), both unchanged from [`search.md`](search.md).
- **No selection:** every agent and setting was chosen before these games. The V3 seed-1 model is the final `policy.pt` after 2M steps; no checkpoint was picked.
- Games aren't paired across candidates: the harness seeds each game from the candidate's spec.

## Results (seed 235, 1,600 games per cell, Wilson 95% CIs)

| Agent | vs 3x `F` | vs 3x `AB` | avg place vs `F` / `AB` |
|---|---|---|---|
| `F` (reference) | 26.6% (24.5-28.8) | 15.2% (13.6-17.1) | 2.32 / 2.60 |
| `AB` (reference) | 34.0% (31.7-36.4) | 26.4% (24.3-28.6) | 2.16 / 2.34 |
| GNN alone (`IL`) | 23.2% (21.2-25.3) | 17.4% (15.7-19.4) | 2.45 / 2.57 |
| GNN + `LA` | 31.6% (29.4-34.0) | 22.2% (20.3-24.3) | 2.23 / 2.45 |
| GNN + `TS` | 36.7% (34.4-39.1) | 25.1% (23.0-27.2) | 2.14 / 2.39 |
| V3 alone (`IL`) | 41.2% (38.8-43.6) | 28.2% (26.0-30.4) | 1.97 / 2.32 |
| V3 + `LA` | 43.9% (41.5-46.3) | 32.4% (30.2-34.8) | 1.98 / 2.21 |
| **V3 + `TS` (final agent)** | **45.1% (42.6-47.5)** | **38.8% (36.4-41.2)** | 1.99 / 2.14 |
| V3 seed 1 alone | 34.8% (32.5-37.2) | 26.3% (24.2-28.5) | |
| V3 seed 1 + `LA` | 42.9% (40.5-45.4) | 32.8% (30.5-35.1) | |
| V3 seed 1 + `TS` | 46.2% (43.8-48.6) | 34.9% (32.6-37.3) | |

No game was truncated. Sources: `results/final_table/summary.csv` and `results/v3_seed1/summary.csv` (see [Reproducing the table](#reproducing-the-table)).

**Sanity checks.** `F` against 3x `F` wins 26.6% and `AB` against 3x `AB` 26.4%; both CIs contain 25%, as they should. The final agent's numbers agree with earlier fresh-seed tests: vs `AB` 38.8% here, 35.6% in round 2 (seed 233) and 35.3% in round 3 (seed 234); vs `F` 45.1% here, 46.9% and 41.5%.

**Comparisons** (two-proportion z-tests, unpaired):

| Comparison | vs 3x `F` | vs 3x `AB` |
|---|---|---|
| PPO alone vs imitation alone (V3 vs GNN, `IL`) | +18.0 points, z = 10.9 | +10.8, z = 7.3 |
| Turn search on V3 (`TS` vs `IL`) | +3.9, z = 2.2 | +10.6, z = 6.4 |
| `TS` vs `LA` on V3 | +1.2, z = 0.7 | +6.4, z = 3.8 |
| `TS` vs `LA` on the GNN | +5.1, z = 3.0 | +2.9, z = 1.9 |
| Final agent vs `AB` in the same seat | +11.1, z = 6.4 | +12.4, z = 7.5 |
| V3 seed 0 vs seed 1, alone | +6.4, z = 3.7 | +1.9, z = 1.2 |
| V3 seed 0 vs seed 1, `TS` | -1.1, z = -0.6 | +3.9, z = 2.3 |

**What it shows:**
1. **Search matters more against the stronger bot.** On V3, turn search adds 4 points vs `F` and 11 points vs `AB`; one-move search gets about 4 vs `AB`. Against `F`, the PPO network alone is already most of the way there.
2. **The imitation GNN, even with turn search, only ties `AB`** (25.1%). Beating `AB` took PPO.
3. **The final agent beats every built-in bot by a wide margin,** and `AB`, the strongest of them, by 11-12 points from the same seat.
4. **Training seed matters for the network alone, less after search.** Seed 1's network alone is 6 points weaker vs `F`; search narrows the gap to within noise vs `F` and 4 points vs `AB`. Pooled over both seeds, V3 + `TS` wins 45.6% vs 3x `F` and 36.9% vs 3x `AB` (3,200 games each).

## Experiment 2: V3 recipe, training seed 1

Ben's V3 command ([`reinforcement_learning.md`](reinforcement_learning.md), "Reproducing V3") with `--seed 1` instead of the default 0, from run A's policy, on a 64-vCPU machine with one L4 GPU, with 48 envs. Training ran the full 2M steps, then the tests above.

```bash
python scripts/train/train_ppo.py --run r4_V3s1 --out runs/V3s1 --resume --init <run A policy.pt> \
    --reward vp --production-reward 1.0 --critic-warmup 30000 --envs 48 --n-steps 1024 --batch-size 2048 \
    --steps 2000000 --save-every 100000 --device auto --opponent-mix "F,F,F=0.85" "F,F,W=0.15" \
    --kl-coef 0.01 --lr 2e-4 --seed 1
python scripts/evaluate/evaluate.py --candidates IL:$P LA:$P:0.25 TS:$P:0.25:8:3 --opponents F AB --games 1600 --seed 235
```

## Run time

25,600 games took 2 h 25 min on 64 vCPUs. Per game per worker: `IL` and `LA` about 1-2 s vs `F`, `TS` 13 s; every game against 3x `AB` 33-44 s.

## Reproducing the table

With the published models:

```bash
G=models/gnn_imitation/best.pt; V3=models/ppo_v3/policy.pt; P=models/ppo_v3_seed1/policy.pt
python scripts/evaluate/evaluate.py --candidates IL:$G LA:$G:0.25 TS:$G:0.25:8:3 IL:$V3 LA:$V3:0.25 TS:$V3:0.25:8:3 F AB \
    --opponents F AB --games 1600 --seed 235 --out-dir runs/eval/final_table
python scripts/evaluate/evaluate.py --candidates IL:$P LA:$P:0.25 TS:$P:0.25:8:3 --opponents F AB --games 1600 --seed 235
```

The raw records of the runs above are in `results/final_table/` (the table) and `results/v3_seed1/` (V3 seed 1): `summary.csv`, `matrix.md`, and every game in `games.tar.gz`. The harness seeds each game from the candidate's name, including its checkpoint path, so a rerun from the published paths plays different games and matches the table only within the confidence intervals. The recorded games can be replayed exactly from their seeds with `catangrip.evaluation.harness.play_game`.
