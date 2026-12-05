# Search

This doc covers the search experiments built on our trained networks: playing `F`'s one-move loop with a learned evaluation in place of `F`'s formula. The first section tries the value head alone, with the milestone MLPs, and shows why a value trained on game outcomes can't rank moves by itself. The second adds a policy prior on top of the GNN (one-move search `LA` and turn search `TS`), sweeps the prior, compares the CNN and `AB`, and tests a value trained specifically for search.

## One-move lookahead with the value alone

*Erik Kizior.*

**Question.** Is our learned value head a better judge of positions than the hand-tuned formula inside Catanatron's `ValueFunctionPlayer` (`F`)?

**Why.** `F` plays one move ahead: for each legal move it plays the move on a copy of the game and scores the result with a fixed formula (public VPs weighted above everything else, then production, and so on). `AlphaBeta`, which searches 2 moves deep with the same formula, looked tied with `F` in the early 200-game baseline ([`evaluation.md`](evaluation.md); later results show `AB` is stronger, see [`final_results.md`](final_results.md)), so search depth isn't what limits these bots; the formula is. Imitating `F` tops out at `F`'s strength (25% against 3x `F`); our best imitation model at the time reached 16% in that 200-game baseline (14% in the 400 games below). A value head trained on the outcomes of 10,000 games is something `F` doesn't have.

**Player.** `ILV:<checkpoint>` ([`catangrip/search/value_player.py`](../catangrip/search/value_player.py)) is `F`'s loop with the formula swapped for a checkpoint's value head: for each legal move, play it on a copy of the game, predict the win probability of the resulting state from the player's view, and play the highest. A move that wins on the spot always scores highest.

**Setup.** 400 4-player games per candidate against three `F` bots, random boards, shuffled seats, Python 3.13, `scripts/evaluate/evaluate.py --opponents F --games 400`. Checkpoints are Deepro's published models ([`imitation.md`](imitation.md)). Those milestone MLP checkpoints aren't included in this release. For `ILV`, the three with the best value predictions on his test set: `teacher_balanced` (lowest Brier score), `outcome_weighted`, and `action_balanced` (lowest log loss).

**Known risks.**

- *States that aren't our turn.* The value head only saw states where it's the encoded player's turn. After `END_TURN` it's another player's turn, so that score is outside the training distribution.
- *Random outcomes.* Rolling, buying a dev card and stealing are scored on one sampled outcome. `F` has the same limitation, so the comparison is fair.

### Results (step 0 baselines and step 1, 2026-11-08)

400 games each against 3x `F`. No game hit the turn limit; seats were balanced.

| candidate | Win rate (95% CI) | Avg place | Avg VPs | Sec/game |
|---|---|---|---|---|
| `F` (reference) | 26% (22%-31%) | 2.36 | 6.8 | 0.5 |
| `IL:action_balanced` (policy, greedy) | 14% (11%-18%) | 2.80 | 5.8 | 0.4 |
| `ILV:teacher_balanced` | 2.5% (1%-5%) | 3.47 | 3.8 | 0.5 |
| `ILV:outcome_weighted` | 0.5% (0%-2%) | 3.52 | 3.6 | 0.5 |
| `ILV:action_balanced` | 2.5% (1%-5%) | 3.42 | 4.0 | 0.5 |

**The learned value head is a much worse judge of moves than `F`'s formula**, in its current form: all three `ILV` players are far below both `F` and the policy alone. By the plan's decision rule (below 16%), the value head can't rank similar moves as it stands.

**A first diagnosis.** Over 8 games of `ILV:teacher_balanced` against 3x `F`, at the 30 decisions where it could afford a settlement or city, it chose `END_TURN` 10 times, building only 16 times. `F` never passes up a VP. Overall it built about half as many settlements and cities as `F` and finished several games with only its 2 starting settlements. This is the known risk above: after `END_TURN` it's another player's turn, a kind of state the value head never saw in training, and it seems to overrate it.

**What this doesn't rule out.** The value head may still be useful within a turn; these games mix that with the `END_TURN` problem. Separating them is the next step.

### Fix attempt: score `END_TURN` by the current state (2026-11-08)

`ILV:<checkpoint>:current` scores `END_TURN` by the state before it, which is still the player's own turn. 400 games each against 3x `F`:

| candidate | Win rate (95% CI) | Avg place | Avg VPs |
|---|---|---|---|
| `ILV:teacher_balanced:current` | 1.3% (0.5%-2.9%) | 3.46 | 4.0 |
| `ILV:outcome_weighted:current` | 1.8% (0.9%-3.6%) | 3.49 | 3.8 |
| `ILV:action_balanced:current` | 0.8% (0.3%-2.2%) | 3.63 | 3.5 |

**No improvement.** The fix did what it was meant to: over 10 games of `ILV:teacher_balanced:current`, it chose `END_TURN` over an affordable settlement or city 3 times in 22, against 10 in 30 before. But winning didn't follow.

**The real problem is that the value head barely reacts to a move.** At those 22 decisions, the best settlement or city raised the predicted win probability by only 0.016 on average over the position as it stood, although it's worth a whole VP. In 32% of them the value head rated building *below* not building. So the `END_TURN` issue was real but minor; the value head's estimates don't separate one move from another.

A likely reason: it was trained to predict who wins from a whole game's outcome, so it learns who's ahead overall, and small differences between neighbouring states are mostly noise to it. Its test Brier score (0.14, against 0.19 for always predicting 25%) shows it knows something about who's ahead, which is a different skill from ranking moves.

### Conclusion and next

By the plan's decision rule (below 16% against 3x `F`), the value head as trained can't be used to rank moves on its own. The next options, cheapest first:

1. **Policy plus value (plan step 3).** Rank moves by the policy, which already reaches 14%-16%, and use the value head only as a small adjustment. Cheap, on the laptop; but given how flat the value head is, a big gain is unlikely.
2. **Train a value head for ranking moves.** For example: targets that change within a game (final VPs, or VPs gained over the next few turns, instead of only win or loss), a loss that compares the states after different moves from the same position, and more `F`-only data.
3. **Self-play RL** starting from `action_balanced` (Track 2). The most promising route past `F` in the long run, and the most expensive.

Not yet tested: the opening placement. `ILV` also chooses its two starting settlements with the value head, and those decisions weren't part of the diagnosis above.

## One-move search on top of the GNN

*Erik Kizior.*

Builds on the GNN imitation model ([`imitation.md`](imitation.md)) and Erick's lookahead player `LA` ([`catangrip/search/lookahead.py`](../catangrip/search/lookahead.py)).

**Question.** Imitation can at best tie `F`. Does searching with the GNN's own value and policy add enough strength to beat it?

**Answer.** Yes. One-move lookahead that scores each move by the GNN's value plus a small weight on its policy wins **30.1% (27.9%-32.4%) of 1,600 games against 3x `F`**. The whole confidence interval is above 25%, which is the project's goal. The prior was chosen on a separate set of games before this run (below). The GNN's policy alone wins 22.7% (1,000 games), and its value alone 10.3%: neither half works without the other.

### Method

`LA:<checkpoint>:<prior>` decides the way `F` does: it plays each legal move on a copy of the game and scores the resulting position, then plays the best move. `F` uses a hand-written formula; `LA` uses

    score(a) = value(s') + prior * log pi(a | s)

where `value(s')` is the GNN's win logit for the position after move `a`, from the mover's view, and `pi` is the GNN's policy over legal moves at `s`. A move that wins on the spot always scores highest. With prior 0 only the value decides; a large prior plays like the policy (`IL`).

- Model: GNN 128x4 trained on `il_f4_v2` (40,000 `F` games), `models/gnn_imitation/best.pt`. No new training.
- Same simulator access as `F`: both try moves on a copy of the real game. Buying a development card on a copy draws the real next card, and dice and steals are single random draws. No hidden information is used beyond what `F` uses.
- About 0.9 s per game per worker (`IL`: 0.5 s), CPU only.

### Results (vs 3x `F`, Wilson 95% CIs)

**1. Prior sweep** (seed 230, 400 games each; `runs/eval/gnn_search_prior/`):

| Agent | Wins | Win rate | Avg VPs |
|---|---|---|---|
| `LA`, prior 0 (value only) | 41 | 10.3% (7.7%-13.6%) | 4.8 |
| `LA`, prior 0.25 | 136 | 34.0% (29.5%-38.8%) | 7.2 |
| `LA`, prior 0.5 | 128 | 32.0% (27.6%-36.7%) | 7.1 |
| `LA`, prior 1 | 115 | 28.8% (24.5%-33.4%) | 6.9 |
| `LA`, prior 2 | 102 | 25.5% (21.5%-30.0%) | 6.7 |
| `LA`, prior 4 | 105 | 26.3% (22.2%-30.8%) | 6.8 |

**2. Baselines** (seed 230, 1,000 games each; `runs/eval/gnn_search_baseline/`):

| Agent | Wins | Win rate |
|---|---|---|
| GNN policy alone (`IL`) | 227 | 22.7% (20.2%-25.4%) |
| `F` | 285 | 28.5% (25.8%-31.4%) |

`F` against three copies of itself must win 25% in expectation; 28.5% is the luck of these 1,000 boards (the harness seeds each candidate's games separately). So 25% is the right yardstick for "as strong as `F`", not `F`'s measured rate.

**3. Confirmation** (prior 0.25 fixed after the sweep, before any of these games; new seed 231, 1,600 games; `runs/eval/gnn_search_confirm/`):

| Agent | Wins | Win rate | Avg place | Avg VPs |
|---|---|---|---|---|
| **`LA`, GNN, prior 0.25** | **482** | **30.1% (27.9%-32.4%)** | 2.24 | 7.0 |

- Against 25%: z = 4.7, one-sided p ≈ 1e-6.
- Against the GNN policy alone (22.7%, 1,000 games): +7.4 points, z ≈ 4.1, p < 0.001.
- The sweep's 34.0% for this prior was optimistic, as expected from picking the best of six; the confirmation's 30.1% is the number to report.

### Checks

| Check | Result |
|---|---|
| Games complete and unique | 1,600 records, 1,600 distinct seeds, all finished, none truncated |
| Independent of the sweep | 0 of the 1,600 seeds appear in the sweep's games (different `--seed`) |
| Prior chosen without these games | 0.25 was fixed from the seed-230 sweep before the seed-231 run started |
| Stable across the run | First 800 games 29.1%, last 800 31.1% |
| Not a seat effect | 32.4%, 30.1%, 31.1%, 26.9% from seats 0-3 (379-420 games each) |
| Same harness as every other agent | `scripts/evaluate/evaluate.py`, unchanged |

### What we learned

1. **The GNN's value can't choose moves on its own, but it can choose among the policy's choices.** Value-only search collapses to 10% (the MLP's collapsed to 2%; see [the value-only section above](#one-move-lookahead-with-the-value-alone)). With a small policy prior the policy rules out bad moves, and the value breaks ties among the plausible ones in a way that adds strength.
2. **Less prior is better, down to a point.** Win rate rises from ~26% at prior 4 to 30-34% at 0.25, then falls to 10% at 0. The best prior may be between 0 and 0.25; not explored yet.
3. **A learned network plus `F`'s own one-move search beats `F`.** Same search, same simulator access; the difference is the GNN's evaluation in place of `F`'s formula.

**Caveats.** One checkpoint and one training seed. The sweep and the confirmation used one opponent type (`F`); not tested in 2-player games (the proposal's original criterion). Results against `AB` are in the section below.

### Deeper: searching the rest of our turn (`TS`)

[`catangrip/search/turn_search.py`](../catangrip/search/turn_search.py), `TS:<checkpoint>:<prior>:<k>:<depth>`. Every legal move gets `LA`'s score; the k best are searched deeper along the rest of our own turn (trade then build, road then settlement), choosing each later move as `LA` would. A root move is scored by its prior term plus the value at the end of its best continuation. Depth counts our moves, so depth 1 is `LA`. The search stops at `END_TURN`, so dice and opponents are never inside it.

**Sweep** (prior 0.25, seed 230, 400 games each vs 3x `F`; `runs/eval/gnn_turn_search/`):

| k | Depth | Wins | Win rate | s/game |
|---|---|---|---|---|
| 3 | 2 | 142 | 35.5% (31.0%-40.3%) | 1.4 |
| 5 | 2 | 132 | 33.0% (28.6%-37.8%) | 1.8 |
| 8 | 2 | 121 | 30.3% (26.0%-34.9%) | 2.1 |
| 3 | 3 | 130 | 32.5% (28.1%-37.2%) | 2.2 |
| 5 | 3 | 129 | 32.3% (27.9%-37.0%) | 3.6 |
| 8 | 3 | 151 | 37.8% (33.1%-42.6%) | 5.4 |
| 3 | 4 | 124 | 31.0% (26.7%-35.7%) | 3.2 |
| 5 | 4 | 128 | 32.0% (27.6%-36.7%) | 7.1 |
| `LA` (depth 1), for reference | | 136 | 34.0% (29.5%-38.8%) | 0.9 |

- **No trend with depth or k.** All eight settings are within noise of each other and of `LA`: 400 games give about ±4.6 points, and the best of eight draws is expected to sit ~3 points above their mean. Pooled, `TS` wins 33.0% (1,057 of 3,200) against `LA`'s 30.9% (618 of 2,000, sweep and confirmation), z ≈ 1.6, p ≈ 0.11.
- **Reading:** searching further along our turn finds continuations, but the value that judges their end positions is the same one that can't rank moves on its own (10% value-only). Extra depth multiplies its errors as much as it adds foresight. The bottleneck is the value, not the search depth.
- **Confirmation of k=8, depth 3** (chosen as the sweep's best; new seed 231, 1,600 games; `runs/eval/gnn_turn_search_confirm/`): **534 wins, 33.4% (31.1%-35.7%)**, our best agent before PPO. Against `LA` prior 0.25 on the same seed (30.1%, 1,600 different games): +3.2 points, z = 1.97, p = 0.049. Against 25%: z = 7.8. The sweep's 37.8% was optimistic, as expected from the best of eight; the confirmation says turn search adds a few points at most, at 6x `LA`'s cost (5.4 s per game).

### Smaller priors, the CNN, and `AB` (2026-11-18)

Seed 230, 400 games per cell, Python 3.13.9. Games in `runs/eval/search_extra/` and `runs/eval/search_vs_AB/`.

| candidate | vs 3x `F` | vs 3x `AB` |
|---|---|---|
| `LA` GNN, prior 0.1 | 30.5% (26.2-35.2) | |
| `LA` GNN, prior 0.15 | 29.5% (25.2-34.1) | |
| `LA` GNN, prior 0.25 (sweep above) | 34.0% | 21.2% (17.5-25.5) |
| `TS` GNN, 0.25:8:3 | | 25.8% (21.7-30.3) |
| `IL` GNN | | 18.0% (14.5-22.1) |
| `F` | | 17.8% (14.3-21.8) |
| `LA` CNN (`il_f4_v1`), prior 0.25 / 0.5 / 1 | 28.0% / 23.2% / 23.0% | |
| `IL` CNN (`il_f4_v1`) | 21.0% (17.3-25.3) | |

- **Priors below 0.25 don't help;** 0.25 stays the choice. Ben found the same for his PPO policy ([`reinforcement_learning.md`](reinforcement_learning.md), phase 3b).
- **The CNN gains from search like the GNN, at prior 0.25 only.** It falls off faster as the prior grows, as in Erick's `il_f4_v2` CNN sweep ([`imitation.md`](imitation.md)).
- **Against `AB`, the imitation GNN's search agents are only about level.** `LA` 21.2% matches Ben's 21.1% on 1,600 games, and `TS` 25.8% has a CI that spans 25%. Beating `AB` took PPO ([`reinforcement_learning.md`](reinforcement_learning.md): 27.0%, then 35.6%).

### A value trained for search (2026-11-18)

**The question.** Value-only `LA` wins 10% and ends its turn where `F` builds. Was that because the value never saw positions where it isn't the encoded player's turn?

**The data** (`configs/datasets/value_v1.toml`): 40,000 games with every player's view saved, `value_sample = 0.25`. It had 20,000 `expert_F4` games and 20,000 `search_LA_F3` games (`LA` GNN 0.25 + 3x `F`).

**Run 2b**: it trained on the `F` games only, starting from `models/gnn_imitation/best.pt` and training the whole network with BCE on "won". It ran 4 epochs at about 4 min each (5.3M train rows) on one L4 GPU.

| | val log loss, epoch 1 / 2 / 3 / 4 | test log loss, all | to move | not to move |
|---|---|---|---|---|
| starting checkpoint | | 0.393 | 0.402 | 0.390 |
| 2b `best.pt` (epoch 1) | 0.389 / 0.415 / 0.514 / 0.520 | 0.396 | 0.407 | 0.393 |

- **It overfit from epoch 2.** Training loss fell to 0.30 while validation loss rose to 0.52. The rows within a game share one label and are highly correlated, so 16,000 training games are few, whatever the row count.
- **It is no better than the starting value, even off-turn.** The starting checkpoint was already as well calibrated on not-to-move rows as on to-move rows. So the 10% value-only result isn't a calibration problem off-turn. More likely, an outcome-trained value can't rank sibling positions after a single move.
- **Not tested in search,** since the test loss shows no gain. Run 2a (all of `value_v1`) was never run.

### Next

- Superseded by PPO ([`reinforcement_learning.md`](reinforcement_learning.md)): the PPO-fine-tuned GNN with the same search wins 46.9% vs 3x `F` and 35.6% vs 3x `AB`.
- If the value is revisited: targets that separate siblings (short rollouts or TD), or a value trained with heavy regularization and early stopping on games from the PPO agent.

### Reproducing it

```bash
G=models/gnn_imitation/best.pt
python scripts/evaluate/evaluate.py --candidates IL:$G F --opponents F --games 1000 --workers 8 --out-dir runs/eval/gnn_search_baseline
python scripts/evaluate/evaluate.py --candidates LA:$G LA:$G:0.25 LA:$G:0.5 LA:$G:1 LA:$G:2 LA:$G:4 \
    --opponents F --games 400 --workers 8 --out-dir runs/eval/gnn_search_prior
python scripts/evaluate/evaluate.py --candidates LA:$G:0.25 --opponents F --games 1600 --seed 231 --workers 8 \
    --out-dir runs/eval/gnn_search_confirm
```

Python 3.13, 8 workers on a laptop: about 2, 6 and 3 minutes.
