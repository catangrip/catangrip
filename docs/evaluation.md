# Evaluation

This doc covers how every agent is evaluated, the baseline bots, and the early results that shaped the project. Sections: the opponent ladder, running the harness, run time, baseline results, adding our own agents, the first imitation model results, where the gap to `F` comes from, and a follow-up on production features and board-shaped networks.

Every agent, from the baseline bots to IL and RL checkpoints, is scored the same way. It plays many 4-player games against three copies of an opponent, on random boards with shuffled seats, and we report its **win rate with a 95% confidence interval**. In 4-player games an agent exactly as strong as its opponents wins **25%**, so a result is convincing when the whole interval is above 25%.

Code: [`catangrip/evaluation/harness.py`](../catangrip/evaluation/harness.py). Command line: [`scripts/evaluate/evaluate.py`](../scripts/evaluate/evaluate.py). Tests: [`tests/test_evaluation.py`](../tests/test_evaluation.py).

## The opponent ladder

| Level | Bot | What it does |
|---|---|---|
| Weak | `R` | Random legal moves |
| Middle | `F` | Scores each move with a hand-tuned value function. Our IL dataset copies it. |
| Strong | `AB` | AlphaBeta search, 2 moves deep, using the same value function |

The result is one table: a row per candidate and a column per opponent. The diagonal (a bot against copies of itself) should be near 25%. That checks the setup is fair.

## Running it

On a laptop, from the repo root:

```bash
python scripts/evaluate/evaluate.py --candidates R W F AB --opponents R F AB --games 200
```

Outputs, in `runs/eval/` (ignored by git):

- `matrix.md`: the table, ready for the report
- `summary.csv`: every number per cell (wins, CI, average place, average VPs, truncated games, seat counts, seconds per game)
- `<candidate>_vs_3x<opponent>.jsonl`: one line per game

**Mixed tables.** An opponent written with `+` seats one bot of each kind, for example `--opponents F+AB+W`. A plain `F` still means three `F` bots. The games go to `<candidate>_vs_mix-<table>.jsonl`. At a mixed table, 25% is no longer the even mark: a weak bot at the table raises everyone else's win rate. So compare a candidate with `F` and `AB` playing as candidates at the same tables, as in [`reinforcement_learning.md`](reinforcement_learning.md) (round 2, phase 5).

Runs are resumable. Rerunning the same command, or the same command with more `--games`, plays only the games that are missing. Use Python 3.12+ for numbers we report: before 3.12, games aren't exactly reproducible from their seeds.

## Run time

These timings are from a 20-game test on a laptop running 20 games at once. Running everything in parallel makes each game slower than running it alone.

| Opponents | Seconds per game |
|---|---|
| 3x `R` or 3x `F` | 0.1–2 (an `AB` candidate: 11–18) |
| 3x `AB` | 50–80 |

The 3x `AB` column costs about 90% of the total. The 200-game table of 4 candidates took 50 minutes on a laptop with 20 workers.

## Baseline results (200 games per cell, laptop, Python 3.11)

2,400 games in 50 minutes, 20 at a time. No game hit the turn limit, and seats were balanced.

| candidate | vs 3x R | vs 3x F | vs 3x AB |
|---|---|---|---|
| R | 22% (17%-29%) | 0% (0%-2%) | 0% (0%-2%) |
| W | 43% (36%-50%) | 0% (0%-2%) | 0% (0%-2%) |
| F | 100% (98%-100%) | 24% (18%-30%) | 21% (16%-27%) |
| AB | 100% (98%-100%) | 27% (21%-34%) | 25% (20%-31%) |

What it shows:

- **The setup is fair.** Every bot playing against copies of itself (the diagonal) lands within its CI of 25%.
- **It separates weak from strong.** `W` beats random players (43%, CI above 25%). `R` and `W` never beat `F` or `AB` (0 of 200 games each), and `F` and `AB` never lose to random players.
- **Corrected 2026-12-01: `AB` is stronger than `F`.** Over 1,600 games on seed 235 (Python 3.12), `AB` wins 34.0% (31.7-36.4%) against 3x `F`, and `F` wins 15.2% against 3x `AB` ([`final_results.md`](final_results.md)). The 200-game result below was too small to see it. Original note:
- **`F` and `AB` are statistically tied in these 200 games.** *Later results:* over 1,600 games on a fresh seed, `AB` won 34.0% (31.7-36.4%) against 3x `F`, so `AB` is the stronger bot; see [`final_results.md`](final_results.md). Neither beats the other with its whole CI above 25%. AlphaBeta at depth 2 is no stronger than the value function it searches with, so "strong" and "middle" are really one level. Average place hints that `AB` is slightly ahead (2.25 vs 2.42 against 3x `F`), but that's well within noise.
- **What this means for our agents:** no built-in bot significantly beats `F`. An agent whose CI against 3x `F` or 3x `AB` is entirely above 25% would be the first.

## Adding our own agents

A candidate can be any name Catanatron's player registry knows. To evaluate the IL or RL model, register a player class under a short code and pass it to `--candidates`.

`IL` is registered by [`catangrip/evaluation/players.py`](../catangrip/evaluation/players.py). It plays the highest-scoring legal move of a checkpoint from the imitation trainer (`scripts/train/train_imitation.py`); an optional second parameter samples with that temperature instead:

```bash
M=runs/deepro_full_models_20261102_210210_519
python scripts/evaluate/evaluate.py --candidates IL:$M/action_balanced/best.pt --opponents R W F --games 200
python scripts/evaluate/evaluate.py --candidates IL:$M/bc/best.pt:0.5 --opponents F --games 200
```

## Imitation model results (200 games per cell, laptop, Python 3.13)

*Deepro Pasha.*

Deepro's five published checkpoints ([`imitation.md`](imitation.md)), each playing its highest-scoring legal move, no search. "Picks the bot's move" is his offline test top-1 accuracy.

| candidate | Picks the bot's move | vs 3x R | vs 3x W | vs 3x F |
|---|---|---|---|---|
| `bc` | 80.8% | 90% (85%-93%) | 75% (68%-80%) | 8% (5%-12%) |
| `teacher_balanced` | 80.5% | 91% (86%-94%) | 74% (68%-80%) | 9% (6%-14%) |
| `outcome_weighted` | 80.6% | 88% (82%-91%) | 75% (68%-80%) | 9% (6%-14%) |
| `action_balanced` | 77.3% | 98% (94%-99%) | 86% (80%-90%) | 16% (11%-21%) |
| `advantage_weighted` | 76.6% | 64% (57%-70%) | 42% (35%-49%) | 5% (2%-8%) |

What it shows:

- **Offline accuracy doesn't predict playing strength.** `action_balanced` is fourth by accuracy but the strongest player: about twice `bc`'s win rate against 3x `F`. Most of the accuracy comes from easy moves (rolling, ending the turn); up-weighting rare actions teaches the moves that decide games, like where to build. Select checkpoints by win rate, not accuracy.
- **No model is near `F` yet.** The best reaches 16% against 3x `F`, where `F` itself gets 24%.

These games were played with a separate script before `IL` existed. Rerunning `action_balanced` through `scripts/evaluate/evaluate.py` gave the same results: 98% against 3x `R`, 15% against 3x `F`.

## Where the gap to `F` comes from (2026-11-08, Python 3.13)

Two tools, both built to find out why the best IL model wins 15% against 3x `F` instead of `F`'s 25%:

- **`LA`, one-move lookahead** ([`catangrip/search/lookahead.py`](../catangrip/search/lookahead.py)). It decides the way `F` does: try every legal move on a copy of the game and play the one leading to the best position. The model's value head scores the positions, not `F`'s formula. An optional `prior` adds the policy's log-probability of each move, so the score is `value + prior * log pi`.
- **F-agreement check** ([`catangrip/evaluation/agreement.py`](../catangrip/evaluation/agreement.py), CLI [`scripts/evaluate/agreement_with_f.py`](../scripts/evaluate/agreement_with_f.py)). In live games against 3x `F`, at every candidate decision, `F`'s formula scores every legal move. The candidate agrees when its move scores as high as `F`'s best. When it doesn't, the size of the gap names what the mistake costs in `F`'s eyes: a VP, production, expansion, or something minor. "Costly" means VP or production.

```bash
M=runs/deepro_full_models_20261102_210210_519
python scripts/evaluate/evaluate.py --candidates LA:$M/action_balanced/best.pt LA:$M/action_balanced/best.pt:1 --opponents R F --games 200
python scripts/evaluate/agreement_with_f.py --candidates F IL:$M/action_balanced/best.pt --games 100
```

**Win rates** (200 games per cell, seed 230):

| candidate | vs 3x R | vs 3x F |
|---|---|---|
| `IL` `action_balanced` (policy only, as above) | 98% (96%-99%) | 15% (11%-21%) |
| `IL` `bc` | 85% (79%-89%) | 14% (10%-19%) |
| `LA` `action_balanced`, value only | 94% (90%-97%) | **2% (1%-4%)** |
| `LA` `bc`, value only | 81% (75%-86%) | **1% (0%-4%)** |
| `LA` `action_balanced`, prior 1 | 100% (98%-100%) | 16% (12%-22%) |
| `LA` `bc`, prior 1 | 98% (94%-99%) | 14% (9%-19%) |

**Agreement with `F`** (100 games against 3x `F` per candidate, about 4,700 decisions each):

| candidate | agrees with F | costly mistakes per game | of those, in the opening | won these games |
|---|---|---|---|---|
| `F` (sanity check) | 99% | 0.0 | 0.0 | 32% (24%-42%) |
| `IL` `action_balanced` | 75% | 3.5 | 1.2 | 16% (10%-24%) |
| `IL` `bc` | 77% | 3.9 | 1.2 | 9% (5%-16%) |
| `LA` `action_balanced`, value only | 47% | 6.9 | 1.7 | 2% (1%-7%) |
| `LA` `action_balanced`, prior 1 | 73% | 3.4 | 1.2 | 19% (13%-28%) |

`F` disagrees with itself only on dice rolls and robber steals, where its score is a new random draw each time. That shows the check works.

**Where `IL` `action_balanced`'s costly mistakes are:**

| when F would play | share of decisions | agrees with F | share of costly mistakes |
|---|---|---|---|
| opening settlement | 4% | 37% | 35% |
| settlement | 5% | 62% | 23% |
| robber | 8% | 68% | 21% |
| road | 15% | 42% | 12% |
| city | 3% | 75% | 10% |
| everything else: ending the turn, discards, trades, dev cards, opening roads | 65% | | 0% |

Full tables for every candidate: `runs/f_agreement/agreement.md` after a run.

What it shows:

- **Searching with the value head makes the model worse.** Value-only lookahead drops from 15% to 2% against 3x `F`, and agreement with `F` from 75% to 47%. For example, it agrees with only 29% of `F`'s cities, passing up a VP. The value head predicts who wins a game reasonably well (test Brier 0.146), but positions one move apart differ far less than its errors. Mixing in the policy (prior 1) plays like the policy alone. To search with a learned value, it has to be trained to rank moves, not just to predict outcomes.
- **The gap is in deciding where to build.** Opening settlements, settlements, cities and the robber are 20% of decisions and 89% of costly mistakes. The opening alone is 4% of decisions and 35% of costly mistakes: the model picks `F`'s opening spot 37% of the time, and a worse spot costs production all game. A likely cause is that `F`'s formula is built on production and reachability features, and encoder `v1` leaves those out (see [`v1.py`](../catangrip/encoding/v1.py)). So the network has to work out each spot's production from the tile and building flags.
- **Mistakes don't compound much.** In live games the model agrees with `F` on 75% of decisions. Offline, on `F`'s own games, its top-1 accuracy is 78.6%. It doesn't fall apart in positions of its own making, so DAgger-style relabeling would likely help less than fixing build decisions.
- **About a quarter of `F`'s decisions are ties** (23% in its own games). There, `F` takes whichever tied move comes first, so the offline top-1 accuracy counts some correct moves as errors. The agreement check counts any tied move as agreement.
- **`bc`'s number against 3x `F` moved** from 8% (5%-12%) in the table above to 14% (10%-19%) here, with different games. The intervals overlap. So `action_balanced`'s lead over `bc` is clear against 3x `R` but not yet against 3x `F`.

## Follow-up: production features and board-shaped networks (2026-11-10, Python 3.13)

Both fixes suggested above for building decisions were tried on `il_f4_v1`, with the same recipe for every model ([`imitation.md`](imitation.md)):

| candidate | vs 3x F | games | agrees with F | costly mistakes per game |
|---|---|---|---|---|
| `IL` MLP 2x256 | 11.9% (10.4%-13.6%) | 1,600 | 80% | 3.2 |
| `IL` MLP + each node's production | 16.3% (13.0%-20.2%) | 400 | 81% | 3.1 |
| `IL` CNN on the board tensor | **20.1% (18.2%-22.2%)** | 1,600 | 95% | 1.0 |
| `IL` GNN (Erik's) | 20.8% (17.1%-25.0%) | 400 | 96% | 0.8 |

- **Production as extra inputs helps some (+4.3 points, p = 0.02); shared spatial structure helps more on building moves.** Road agreement rises from 40% to 91%, and costly mistakes fall from 3.2 to 1.0 per game.
- **The opening is now the largest source of costly mistakes**, 57% of the CNN's.
- **The spatial models copy `F` on 95% of decisions,** so imitation is close to its ceiling of about `F`'s 25%.

Next candidates, in order:
1. PPO starting from the CNN or GNN policy. Done 2026-11-20 ([`reinforcement_learning.md`](reinforcement_learning.md)):
   - The CNN reached 27.5% and the GNN 29.8% vs 3x `F`, alone.
   - The GNN reached 37.7% vs 3x `F` and 27.0% vs 3x `AB` with one-move search.
2. A scorer trained to rank the positions after each move, with `F`'s choices as labels.
3. More data (`il_f4_v2`).
4. DAgger.
