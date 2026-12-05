# Data

This doc covers the simulated game datasets the models train on: the datasets we made, how they are generated and versioned by config, the design decisions behind them, and the on-disk format. Sections: datasets, generating a dataset, design decisions, state features, and dataset format.

**Setting: 4-player games only.** Every game has 4 players on a random base map with shuffled seats. Catanatron shuffles seats by default.

Bot codes: `R` Random, `W` WeightedRandom, `F` ValueFunction, `AB` AlphaBeta.

## Datasets

Each dataset is one config in `configs/datasets/`; a new dataset gets a new TOML and name.

- **`pilot_4p`**: 20 games of each of the six `milestone_4p_v1` matchups below, run first for per-matchup timings.
- **`milestone_4p_v1`**: 10,250 games over six matchups, from four `AB` bots to `W`/`R` tables (below); used for the first imitation models ([`imitation.md`](imitation.md)).
- **`il_f4_v1`**: 10,000 games of four `F` bots (seed 230), about 3.4M moves, every one an `F` move; used for the MLP, CNN and first GNN imitation comparison ([`imitation.md`](imitation.md)).
- **`il_f4_v2`**: 40,000 more games of four `F` bots, same settings as `il_f4_v1` except the seed (231), so no game repeats; about 13.8M moves. The paper's main imitation dataset ([`imitation.md`](imitation.md)).
- **`value_v1`**: value data only, 20,000 games of four `F` bots plus 20,000 games of our `LA` agent (GNN value + 0.25 x log policy) against three `F` bots; a random 25% of positions are recorded, each from all four players' views. Made for training a value that search can use ([`search.md`](search.md)).

## Generating a dataset

The procedure is fixed in `scripts/data/generate_dataset.py` and a config file. Every game gets a seed derived from the config, so the whole dataset can be regenerated exactly.

```bash
# Pilot: small, gives timing for every matchup
python scripts/data/generate_dataset.py configs/datasets/pilot_4p.toml

# Full milestone dataset (after setting game counts from the pilot)
python scripts/data/generate_dataset.py configs/datasets/milestone_4p_v1.toml
```

Matchups of `milestone_4p_v1` (and, at 20 games each, `pilot_4p`):

| Matchup | Seats | Games | Used for |
|---|---|---|---|
| `expert_AB4` | AB, AB, AB, AB | 2,000 | policy + value |
| `expert_AB2-F2` | AB, AB, F, F | 2,000 | policy + value |
| `expert_F4` | F, F, F, F | 4,000 | policy + value (cheap, adds volume) |
| `mixed_AB-F-W-R` | AB, F, W, R | 1,000 | value |
| `mixed_F-W-W-R` | F, W, W, R | 1,000 | value |
| `weak_W2-R2` | W, W, R, R | 250 | value (small, sanity check) |

**Pilot results** (2026-10-30, 20 games per matchup, 10 games running in parallel on one laptop; none hit the turn limit):

| Matchup | Seconds per game | Moves per game | Wins in 20 games |
|---|---|---|---|
| `expert_AB4` | 19.7 | 342 | AB 20 |
| `expert_AB2-F2` | 8.1 | 307 | F 11, AB 9 |
| `expert_F4` | 0.7 | 344 | F 20 |
| `mixed_AB-F-W-R` | 2.9 | 263 | AB 11, F 9 |
| `mixed_F-W-W-R` | 0.2 | 269 | F 20 |
| `weak_W2-R2` | 0.1 | 805 | W 14, R 6 |

At the game counts in `milestone_4p_v1.toml`, that's about **1.7 hours** with 10 workers. It gives about **3.4M positions** (2.7M from the expert matchups the policy trains on) and takes about **7 GB** on disk. AlphaBeta games are 85% of the cost.

**Reproducibility:** use Python 3.12 or newer. On 3.11, bots break ties differently from run to run, and the script refuses to run. AlphaBeta also has a 20-second limit per decision. Its decisions take far less, but on a badly overloaded machine the limit could cut its search short.

## Design decisions

| Decision | Choice | Why |
|---|---|---|
| Player count | 4 only | One input size (1,002 features) and one move list (370 moves) for every model |
| Policy training data | Only games where all 4 seats are strong bots (`AB`, `F`) | The policy copies every move it sees, so weak moves must not be in its data |
| Value training data | All games, including weak bots | Weak-bot games show the value net positions strong bots never reach |
| Which bot made a move | Not stored per row | Each matchup goes to its own folder, and the manifest says what each matchup is for |
| Legal move mask | Not stored | The game and the Gym environment provide it live; it can be re-derived from the JSON logs |
| AlphaBeta's search scores | Not stored | We build our own evaluator and search, not a copy of theirs |
| File format | One parquet file per game, plus a full JSON game log | Splits by game are easy, and the logs let us re-encode later without re-simulating |
| Value target | `RETURN` (+1 win / −1 loss) as the main target; final victory points as an extra target | Only 1 row in 4 is a win, and victory points give a denser signal |

- **Games with no winner.** Catanatron stops a game after 1,000 turns, and those games produce no parquet rows. We log them in the manifest and keep their JSON. None happened in the pilot, in all 10,250 games of `milestone_4p_v1`, or in any evaluation game so far.
- **Teacher bots: `F` only after `milestone_4p_v1`.** `AB` and `F` looked statistically tied in the 200-game baseline ([`evaluation.md`](evaluation.md)), but `AB` games cost about 20x more (85% of `milestone_4p_v1`'s generation time). So later datasets are `F`-only, like [`il_f4_v1`](../configs/datasets/il_f4_v1.toml). (A later 1,600-game test found `AB` stronger than `F`; see [`final_results.md`](final_results.md).)

## State features (v1)

The features start from Catanatron's feature vector (the `F_*` columns, from `catanatron/catanatron/catanatron/features.py`). It:

- puts the player making the move first, as `P0`, with the others in seat order
- shows the mover's own hand, but only card counts and dev cards already played for opponents

## Dataset format

```
data/raw/<dataset name>/
  dataset.json              config used, Catanatron commit, start time
  manifest.jsonl            one line per game (see below)
  <matchup>/parquet/<game_id>.parquet   one row per move (finished games only)
  <matchup>/json/<game_id>.json.gz      full game log (every game)
```

**Parquet rows** (one per move, from the mover's point of view):

| Columns | Contents |
|---|---|
| `F_*` (1,002) | State before the move; the mover is `P0` |
| `BT_*` (optional) | Board tensor, 21×11×20, flattened |
| `ACTION`, `ACTION_TYPE` | Move taken: index into the 370 possible moves, and its type |
| `RETURN` | +1 if the mover won the game, −1 otherwise |
| `VICTORY_POINTS_RETURN`, `TOURNAMENT_RETURN` | Mover's final victory points, or a win-plus-points mix |
| `DISCOUNTED_*` | The above, discounted by 0.99 per remaining move |

The board tensor adds 4,620 values per row, about 4.6× the features; every dataset config here leaves it out (`include_board_tensor = false`).

**Manifest fields:** `game_id`, `matchup`, `use_for`, `split` (train/val/test, assigned per game), `seed`, `seating` (bot in each seat, in turn order), `status` (`finished` or `truncated`), `winner_seat`, `winner_bot`, `final_vps`, `num_turns`, `num_moves`, `seconds`.

Every config splits games 80% / 10% / 10% into train / val / test, assigned per game, never per move. `value_v1` writes no per-move parquet tables or JSON logs (`save_parquet = false`, `save_json = false`): it records value positions only.
