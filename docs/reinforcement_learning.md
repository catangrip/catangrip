# Reinforcement learning

This doc covers the PPO fine-tuning of our imitation networks: first on the MLP imitation model, then on the GNN and CNN, and finally the round 2 and round 3 experiments that produced the final agent (PPO V3 plus turn search). It starts with a plain-language overview, then the plan for beating `F` with RL, the technical record of the MLP work, and the full record of PPO on the GNN and CNN (round 1, round 2 with V1/V2/V3 and the search choice, and round 3's sweep over every table of bots).

## Overview in plain words

*Ben Nguyen.*

_First written up 2026-11-09 and updated 2026-11-20. The detailed technical versions, with every command and number, are [PPO on the MLP](#ppo-on-the-mlp-technical-record) and [PPO on the GNN and CNN](#ppo-on-the-gnn-and-cnn) below._

### The one-sentence version

We took the team's best Catan AIs and let them keep practicing by playing thousands of games, with one extra lesson: good settlement spots matter.
- **The first time** (Nov 9, Deepro's model), the result beat the starting model: **17.7% wins vs 14.0%**.
- **The second time** (Nov 20, Erik's GNN), it beat **every built-in bot**:
  - **29.8%** against three F bots on its own;
  - **37.7%** with Erik's one-move search added;
  - **27.0%** with search against three AlphaBeta bots.
- **The third time** (Nov 20, round 2), we let practice change the model more freely and added a deeper search:
  - **35.6%** against three AlphaBeta bots;
  - **46.9%** against three F bots, which is close to half of all games.

  Anything above 25% means better than the bots.

---

### Background in plain words

**F** is Catanatron's strongest bot. Before every move, it tries each option and scores the result with a hand-written formula: points, how many resources you'll collect, places you can still build, and so on. Our goal is an AI that beats F. In a 4-player game, someone exactly as good as the other three wins 1 game in 4 (25%), so "beating F" means winning more than 25% against three F bots.

**Imitation learning (Deepro's part)** is learning by copying. Deepro recorded about 2 million moves made by strong bots and trained a neural network to predict "what would the expert do here?" His best model, `action_balanced`, wins about 14–15% against three F bots. Decent, but below F's own 25%.

**Reinforcement learning (my part)** is learning by trial and error. The AI plays games, gets rewarded for good results, and slowly does more of what got rewarded. The method we use is **PPO**, a standard, reliable RL algorithm.

**The big idea:** don't start RL from zero. Start from Deepro's model, which already plays reasonably, and let practice polish it.

---

### What I built

1. **A practice arena** (`catangrip/rl/env.py`). Our AI sits at a table with 3 Catanatron bots and plays real games. It sees the board the same way Deepro's model does (the team's shared "board → 1,002 numbers" code) and can only choose legal moves.
2. **A "brain" shaped exactly like Deepro's** (`catangrip/rl/ppo.py`). So I can copy his trained model straight in. A test checks that right after copying, it makes the same moves Deepro's model would.
3. **A way to grade it with Erick's scoreboard** (`catangrip/rl/player.py`). A trained RL model shows up in Erick's evaluation script as a bot called `PPO:`, so it gets exactly the same test as everyone else's models.

Practice happens in my arena. The final grade always comes from **Erick's scoreboard**, which plays a fixed set of games and reports a win rate with error bars.

---

### The experiments, as a story

#### Attempt 1: just practice (made it worse)
I copied Deepro's model in and let PPO practice with normal settings.
- Against weak Random bots: **98% → 91%** wins.
- Against F: **14% → 10%**.

**Why?** The AI has two parts. The **move-picker** was copied from Deepro, so it starts out good. The **judge**, which estimates "is this going well?", starts out knowing nothing. Early on, the clueless judge gives confident but wrong feedback, and the move-picker changes in the wrong direction. Imagine a good student getting a new coach who doesn't understand the game yet: following that coach too eagerly makes the student worse.

#### Attempt 2: be careful (stopped the damage)
- **Let the judge learn by itself first,** with the move-picker frozen.
- **Then only make small changes.**

Result: **13%**, about the same as Deepro's model. No damage, but no improvement either.

#### Attempt 3: "don't forget" + mixed opponents (still no gain)
- **A "don't forget what you learned" rule:** the AI keeps a frozen copy of Deepro's model and gets a penalty for drifting away from it. It can only change moves where the rewards keep pushing it.
- **Mixed opponents:** some practice tables had a weaker bot, so the AI wins more often and has more to learn from.

Result: about the same as Deepro's model again (12–16%, within noise).

**What was still wrong:** against F, our AI wins only about 8% of practice games. A win or loss at the end of a 300-move game barely tells the AI *which* moves were good or bad.

#### Attempt 4: reward good building spots (this worked)
Erick's analysis found that Deepro's model mostly loses through **bad building decisions, especially its very first settlement**. A bad spot means fewer resources on every dice roll for the rest of the game.

So I added a reward for **how many resources you expect to collect per dice roll**. Building on a great spot (say, next to a 6 and an 8) now gets rewarded the moment it happens, not 100 turns later. I used a standard trick called potential-based reward shaping. These bonuses always cancel out over a full game, so they speed up learning without changing what "playing well" means.

Result: the AI's win rate in practice games against F rose from about 7% to 13%, and the final test went like this:

| Against 3 F bots, 1,600 games each | Win rate | Average finishing place | Average points |
|---|---|---|---|
| Deepro's best model (imitation only) | 14.0% | 2.75 | 5.87 |
| **Our RL model** | **17.7%** | **2.64** | **6.15** |

#### Attempt 5: the same recipe on a better brain (beat every bot)

By November 20 the team had better models than the one in Attempt 4:
- **Erik's GNN,** which reads the board as a map of connected spots: 23.5% against three F bots.
- **Erik's one-move search** with that GNN: try each move, then ask the network how good the result looks. That reached 30.1%.

I used Attempt 4's exact recipe, but practiced the GNN itself. The new part (`catangrip/rl/net_policy.py`) lets PPO train any of the team's networks. It also saves the result in the same format as the imitation models, so Erik's search can use the practiced network with no changes.

A 64-core machine ran 48 practice games at once and played 2 million moves in about an hour. On the laptop, that would have taken days.

| Against 3 bots, 1,600 games each | vs F | vs AlphaBeta |
|---|---|---|
| Erik's GNN alone | 23.5% | |
| Erik's GNN + search | 30.1% | 21.1% |
| **GNN after practice, alone** | **29.8%** | |
| **GNN after practice + search** | **37.7%** | **27.0%** (3,200 games) |

**AlphaBeta** is Catanatron's other strong bot. It looks two moves ahead, and it's about as good as F. Before this, our best agent lost to it (21%). Now we win 27%, so we're above 25% against every built-in bot.

**It wasn't a fluke:**
- **A second practice run with a different random start** got almost the same numbers: 29.3% and 36.9%.
- **The same recipe on Erick's CNN** helped just as much: 20% → 27.5% alone, and 26% → 34% with search.

**One thing went wrong, and it got worked around:** **practicing against AlphaBeta made training about 6× slower.** All 48 games move forward together, so every step waits for the slowest AlphaBeta decision. So the AI practiced against F only, and we tested it against AlphaBeta afterward. Practice against F still made it better against AlphaBeta.

#### Attempt 6: loosen the leash (round 2, the biggest jump)

Since Attempt 3, the AI has had a "leash": a penalty for drifting away from the model it started from. That stopped the early damage, but it might also stop the AI from getting much better. So one job (7.6 hours) tried three ideas, each practicing 2 million more moves from Attempt 5's model:
- **V1, practice longer:** a little better against AlphaBeta, no better against F.
- **V2, practice against copies of itself:** about the same as V1.
- **V3, loosen the leash** (penalty a third as strong, learning twice as fast): **much better**, against both bots.

The job chose the winner automatically, on "practice exam" games: first the model (V3), then the search setting (looking 3 moves deep at the 8 best options). Then it gave that one agent a "final exam" on new games:

| Final exam, new boards | vs 3 F bots (1,600 games) | vs 3 AlphaBeta bots (3,200 games) |
|---|---|---|
| Attempt 5's agent | 35.1% | 27.1% |
| **Round 2's agent** | **46.9%** | **35.6%** |

**Against mixed tables too.** At a table like "F + AlphaBeta + Weighted-random", 25% is no longer the fair mark, because a weak bot at the table makes it easier for everyone else to win. So we put F and AlphaBeta in our AI's seat at the same tables and compared:

| Table | Our AI | AlphaBeta in our seat | F in our seat |
|---|---|---|---|
| F + AlphaBeta + Weighted-random | **47%** | 37% | 30% |
| AlphaBeta + AlphaBeta + F | **40%** | 30% | 22% |
| F + F + AlphaBeta | **43%** | 29% | 20% |
| F + Weighted-random + Random | **67%** | 58% | 51% |

Our AI wins the most at every table. Against all-weak tables (3 Random or 3 Weighted-random bots), everyone wins about 99%, so those tables can't tell the bots apart.

#### Round 3: every mix of bots

To make sure the AI isn't just good against one kind of opponent, we played it at **every possible table** built from five bots: Random, Weighted-random, Victory-Point, F and AlphaBeta. That's 35 different tables, 68,000 games, one overnight job. Again, AlphaBeta and F also played from the same seat at the same tables, so we know what "normal" looks like at each one.

| Tables | Our AI | AlphaBeta in our seat | F in our seat |
|---|---|---|---|
| With F but no AlphaBeta (10 tables) | **59%** | 50% | 43% |
| With one AlphaBeta (10 tables) | **55%** | 43% | 37% |
| With two AlphaBetas (4 tables) | **43%** | 32% | 25% |
| Three AlphaBetas | **35%** | 24% | 16% |
| Only weak bots (10 tables) | 99.6% | 99.6% | 98.8% |

- **At 24 of the 25 tables with a strong bot, our AI beats both AlphaBeta and F** by more than luck could explain. At the 25th, it's still ahead, by 5 points.
- **It stays about 10 points ahead of AlphaBeta however strong the table gets,** from one AlphaBeta up to three.

---

### How we know it's real, not luck

- **Many games:** 1,600 each, so the error bars are small (about ±2 points).
- **Practice exam vs. final exam:** I picked the best model on one set of games, then reported it on a different set it had never been chosen on. Picking the best of several on the same games you report would flatter the winner.
- **A statistics check:** a gap this big would happen by chance about 0.4% of the time (p = 0.004).

---

### Honest caveats

- **Attempt 4's model (Deepro's) doesn't beat F.** 17.7% is under 25%. Attempt 5's models do.
- **The AlphaBeta result needed two rounds of games.** After the first 1,600 games, the error bar just touched 25%. So the same model played 1,600 more on new boards, and pooled over all 3,200 games it's clearly above 25%. Later rounds played more models against AlphaBeta: see [Round 2 results](#round-2-results-2026-11-20).
- **We don't know exactly why the mixed-opponent version beat the F-only one** in Attempt 4.
- **The production reward uses F's own formula for "good spots".** That's great for catching up to F, but it might limit how far past F it can go.

### What's next

1. **Done in round 2:** the second practice run also beats AlphaBeta (28.6%), and both longer practice and deeper search were tried.
2. **Done in round 3:** every mix of bots (see above).
3. **Loosen the leash even more,** and repeat V3 with a different random start.
4. **Reward other things F's formula values,** like having good places left to expand to.

### Try it yourself

```bash
pip install -e ".[rl]"
M=runs/deepro_full_models_20261102_210210_519/action_balanced/best.pt
python scripts/train/train_ppo.py --run my_run --opponent-mix "F,F,F=0.6" "F,F,W=0.4" --steps 300000 \
    --init $M --kl-coef 0.03 --production-reward 1.0 --critic-warmup 30000 --lr 1e-4
python scripts/evaluate/evaluate.py --candidates IL:$M PPO:runs/rl/my_run/model.zip --opponents F --games 400
```
Training takes about 40 minutes on a laptop. Keep the computer awake, since sleep pauses it.

For the GNN version (Attempt 5), pass `--init models/gnn_imitation/best.pt` and use the settings in [PPO on the GNN and CNN](#ppo-on-the-gnn-and-cnn). It's about 2 million steps, so it needs a much bigger machine than a laptop. Then play the result with `IL:<out>/policy.pt` or `LA:<out>/policy.pt:0.25`.

## Plan: beating F with RL

**Goal.** An agent whose win rate against three `ValueFunctionPlayer` (`F`) bots has a 95% CI entirely above 25%, over about 900 games (the project's success criterion).

**Why RL.** Imitating `F` tops out at `F`'s strength: our best imitation model wins 14%-16% against 3x `F`, and a perfect copy would win 25%. Search on top of our value head failed because the value head can't rank moves ([`search.md`](search.md)). RL optimizes the thing we measure: the reward is winning against `F`, so the agent can learn `F`'s weaknesses instead of inheriting them. `F` is deterministic and doesn't adapt to being exploited.

**Two phases.**

| Phase | What | Where | Status |
|---|---|---|---|
| A | A better starting policy: imitation on `F`-only games, ideally a close copy of `F` | `il_f4_v2` (40,000 new games, 3x512 network); `il_f4_v1` (2x256) | done: no gain over Deepro's `action_balanced` (both 14% vs 3x `F`) |
| B | PPO fine-tuning of an imitation policy, playing against 3x `F` | Ben's `catangrip/rl/` and `scripts/train/train_ppo.py` ([overview](#overview-in-plain-words), [technical record](#ppo-on-the-mlp-technical-record)) | built; best so far 17.7% vs 3x `F` (laptop runs) |

### Phase A: imitation on F-only data

Deepro's best model (`action_balanced`) was trained on `milestone_4p_v1`, where half the expert moves come from `AlphaBeta` games. `il_f4_v1` has 10,000 games of four `F` bots, about 3.4M moves, all from the bot we're trying to beat.

**Training.** The run trains `action_balanced` (rare actions up-weighted, the strategy that played best) with the same settings as Deepro's campaign: 2 hidden layers of 256, 10 epochs, checkpoint selected by validation loss. Then it plays the new model, Deepro's `action_balanced` and `F` itself, 400 games each against 3x `F`, in the same run.

**Compute.** About 1-1.5 h on 16 CPUs (measured locally at about 9,000 moves per second on 4 cores; the trainer streams games from disk, so a GPU would barely help), plus a few minutes of games.

**Scaled-up run.** A second run generates `il_f4_v2` (40,000 more `F`-only games, a different seed, about 13.8M moves, ~28 GB) and trains a wider and deeper network on it: 3 hidden layers of 512 (about 1.2M parameters) against Deepro's 2 of 256 (about 0.4M). The question it answers: does more capacity let imitation capture higher-order relationships that the small network misses, particularly in building moves, where the models are weakest? The trainer's `--num-layers` option is new; earlier checkpoints load as 2-layer networks. Expected time on 32 CPUs: ~3 h of generation, ~4-5 h of training. The first target is a close copy of `F`: about 25% against 3x `F`.

**Decision.** Phase B starts from whichever model wins most against 3x `F`.

#### Result (2026-11-09)

32 CPUs, 5 h 7 min in total. Generated `il_f4_v2` (40,000 games of four `F` bots, seed 231), trained `action_balanced` with 3 hidden layers of 512 for 10 epochs, then played 400 games per candidate against 3x `F`.

| candidate vs 3x `F` (400 games) | win rate (95% CI) | avg place | avg VPs |
|---|---|---|---|
| new: `action_balanced`, 3x512, `il_f4_v2` | 14% (11%-17%) | 2.72 | 5.9 |
| Deepro's `action_balanced`, 2x256, `milestone_4p_v1` | 14% (11%-18%) | 2.80 | 5.8 |
| `F` | 26% (22%-31%) | 2.36 | 6.8 |

- **No gain in playing strength.** The two models are tied, and the gap in average place is within noise at 400 games.
- **Closer to `F` move by move.** The new model's final validation top-1 is 86.7% (cross-entropy 0.379, Brier 0.149; test Brier 0.143), against 77.3% for Deepro's model. These come from different datasets, so they aren't directly comparable. Either way, matching more of `F`'s moves didn't turn into more wins.
- **Data and capacity changed together,** so this run can't say which one didn't help. Separating them would take retraining the 2x256 network on `il_f4_v2` (the games already exist). With RL already ahead, that is low priority.
- **What's next:** accuracy by move type (`scripts/evaluate/accuracy_by_move_type.py`) on `il_f4_v2`'s test games, to see whether the new model's building moves improved.

### Phase B: PPO against 3x F

**Status.** Phase B is built on Ben's PPO code (`catangrip/rl/`, sb3-contrib `MaskablePPO`): a Gymnasium environment with our features, actions and legal masks; a PPO network shaped like the imitation model, started from its weights; a `PPO:<model.zip>` player for the harness. Full write-up and every run: [PPO on the MLP](#ppo-on-the-mlp-technical-record); plain-language version: [Overview in plain words](#overview-in-plain-words).

**Best result so far** (Ben, laptop, 300k steps): starting from Deepro's `action_balanced`, with a KL penalty toward the imitation policy (`--kl-coef 0.03`), a reward bonus for raising expected production per dice roll (`--production-reward 1.0`), a critic warm-up, and a mix of opponent tables (60% `F,F,F`, 40% `F,F,W`): **17.7% (15.9%-19.6%) vs 3x `F` over 1,600 test games**, against 14.0% for the imitation model on the same seeds (p = 0.004). Plain PPO from the imitation weights made the policy worse (14% to 10%).

**Next.**

1. Scale the winning recipe: 2-3 training seeds, 1M+ steps, many parallel environments (`--envs`).
2. Score snapshots with the harness, not the training curve: `python scripts/evaluate/evaluate.py --candidates PPO:runs/rl/<run>/model.zip --opponents F --games 1600`.
3. Starting model: Deepro's 2x256 `action_balanced`. The 3x512 model plays no better (phase A above), and the PPO network is currently fixed at 2 layers.

The custom PPO loop designed below was not built. It is kept for its reasoning (settings, throughput, risks); the sb3 implementation covers the same ideas.

### Phase B: original custom-loop design (superseded)

**Loop.** Repeat for each iteration:

1. *Collect.* N worker processes each play full games: our agent in one seat, `F` in the other three, Catanatron's seat shuffle. The agent samples moves from its policy over legal actions. For each of its decisions with more than one legal move, record the features (`v1.features`, 1,002 numbers), the legal-move mask (`encoding/actions.py`, 370), the action, its log-probability under the current policy, and the critic's value. At the end, record the outcome.
2. *Update.* One process computes advantages (GAE) and runs a few epochs of PPO's clipped objective on the batch, then sends the new weights to the workers.
3. *Track.* Log the training win rate (sampling policy), policy entropy and KL. Every K iterations, save a checkpoint and play it greedily (`IL:`) against 3x `F` with the harness.

**Model.** The same network as imitation (`PolicyValueNet` in `deepro_model.py`, input normalization fixed from the starting checkpoint), so checkpoints load in the `IL` player and the harness unchanged. The value head, which predicts the win probability, is the critic: with a reward of 1 for a win and 0 otherwise, the expected return *is* the win probability, so the imitation value head is already a sensible critic to start from.

**Objective and settings to start from.**

| Setting | Start value | Why |
|---|---|---|
| Reward | +1 win, 0 otherwise | What we measure. Optional: a small bonus per VP gained (`--vp-bonus`, off by default) if learning is too slow |
| Discount, GAE lambda | 1.0, 0.95 | Episodes always end; no reason to prefer early wins |
| PPO clip, epochs per batch | 0.2, 4 | Standard |
| Penalty for drifting from the starting policy | KL coefficient 0.02, lowered over time | Keeps early noisy updates from wrecking what imitation taught |
| Entropy bonus | 0.01 | Keeps exploring |
| Critic warm-up | 2-5 iterations updating only the value head | The imitation value head was trained on `F`'s games, not ours |
| Games per iteration | 512 | About 40,000 agent decisions |

**Throughput estimate.** About 1 s per game with one agent seat, so 32 workers give about 30 games per second: one iteration of 512 games in under 20 s of play, about 150 iterations (77,000 games) per hour. A 24 h job is about 3,500 iterations, 1.8M games. CPUs only; the model is small.

**Code, as planned.** The final implementation uses Stable-Baselines3's maskable PPO instead of a hand-written collection loop, so there is no separate sampling agent or rollout module: games are played by the environment in `catangrip/rl/env.py`.

| File | Contents |
|---|---|
| `catangrip/rl/ppo.py` | Advantages (GAE), the PPO loss with the KL penalty, one update step |
| `scripts/train/train_ppo.py` | The loop above: worker pool, updates, logging, checkpoints, resume |
| `tests/test_rl.py` | A recorded decision matches the game; log-probabilities match the model; GAE on a hand-worked example; a few iterations against `R` raise the win rate; checkpoints load in `IL` |

**Before scaling up.** Run locally against 3x `R` first: a working PPO loop should push an already-strong policy toward 100% within a few iterations. Then a short run against 3x `F` to check throughput and that nothing diverges.

**Risks.**

- *Sparse reward.* One signal per game of about 80 decisions. Starting from a policy that already wins about 15% is what makes this workable; from scratch it would barely learn.
- *Sampling vs greedy.* Training plays by sampling; evaluation plays greedily. The two win rates can differ, so the harness evaluation is the number that counts.
- *Exploiting only F.* An agent tuned against 3x `F` may not generalize to other opponents. That's fine for the success criterion; check it afterwards against `R`, `W` and `AB`.

## PPO on the MLP: technical record

*Ben Nguyen.*

_Written 2026-11-09; updated 2026-11-20 with PPO on the GNN and CNN. The plain-language explainer is the [overview](#overview-in-plain-words) above._

### Update 2026-11-20: PPO on the GNN and CNN

Full record: [PPO on the GNN and CNN](#ppo-on-the-gnn-and-cnn).

**Results.** All are final models chosen in advance, on test seed 231 with 1,600 games each:

| Agent | Result |
|---|---|
| PPO-fine-tuned GNN, alone | 29.8% vs 3×F, up from 23.5% |
| PPO GNN + `LA:…:0.25` | 37.7% vs 3×F, up from 30.1% |
| PPO GNN + `LA:…:0.25` vs 3×AB | **27.0% (25.5–28.6%) over 3,200 games**, up from 21.1% |
| Second training seed | 29.3% alone / 36.9% with search |
| CNN after PPO | 27.5% alone / 34.0% with search, up from 20.3% / 26.3% |

The best model (run A) is published at `models/ppo_run_a/policy.pt`.

**Recipe.** Same as the MLP winner, on the imitation net itself:
- 85% `F,F,F` / 15% `F,F,W` tables
- KL β 0.03, production reward 1.0, critic warm-up 30k
- lr 1e-4, batch 2048, 2M steps
- 48 envs on a 64-vCPU machine with a GPU (about 510 steps/s, 66 min)

**New code:**
- **`catangrip/rl/net_policy.py`:**
  - `ImitationNetPolicy(MaskableActorCriticPolicy)` wraps any `build_model` net (GNN/CNN/MLP).
    - The actor uses the net's logits.
    - The critic is `value_scale*(2σ(win logit)−1)+value_offset`.
    - An optional frozen `anchor` deepcopy is kept; `evaluate_actions` returns −KL(anchor‖current) as the "entropy".
    - `set_actor_trainable` freezes everything except `net.value`, scale and offset.
  - `network_spec(ckpt)` puts config, statistics, feature_columns, action encoding and vocabulary, and the state dict into `policy_kwargs`.
  - `save_imitation_checkpoint(model, path)` writes the imitation checkpoint format (plus a `ppo` info key), so `IL:`/`LA:`/`TS:` play it.
- **`CatanEnv(raw_observations=True)`** returns raw `v1.features`. The GNN and CNN normalize internally.
- **`train_ppo.py` flags:**
  - `--net-policy`, automatic for GNN/CNN `--init`
  - `--device`, `--n-steps`, `--batch-size`
  - `--save-every` writes `latest.zip` plus `policy_<steps>.pt`
  - `--out`, the output folder
  - `--resume` continues from `<out>/latest.zip`; the critic warm-up respects `num_timesteps`, and GameLogger appends to `progress.csv`
  - the end of training writes `policy.pt`
- **`tests/test_rl.py`:** 10 tests, which pass.

**Gotchas learned:**
- **AB at training tables makes the lockstep `SubprocVecEnv` about 6× slower** (251 → 42 steps/s locally, 73 vs about 510 on the 64-vCPU machine). Each step waits for the slowest AB decision. Train on F tables and *test* on AB; the gain still transfers (+5.7 points vs AB).

### TL;DR (MLP work, 2026-11-09)
- **Result:** PPO initialized from Deepro's `action_balanced` IL checkpoint, trained with a KL anchor to that policy, an opponent mix and potential-based production shaping, **beats the IL checkpoint vs 3×F: 17.7% (283/1600) vs 14.0% (224/1600), z = 2.86, p = 0.004** on held-out seeds. Winning model: `runs/rl/prod_mix_kl0.03/model.zip` (not published).
- **The ingredient that mattered:** potential-based reward shaping on expected production per roll. KL anchor + critic warm-up are what keep PPO from *degrading* the IL policy; alone they give no gain.
- **Plain PPO from an IL init degrades it** (98% → 91% vs R, 14% → 10% vs F). Don't repeat the default-settings run.

### Environment gotchas (Windows laptop: 8 cores, 15.5 GB RAM, no CUDA)
- **The venv is `venv/`** (not `.venv/`), Python 3.13. Use `venv/Scripts/python`.
- **Windows Application Control blocks pandas 3.1's DLLs.** pandas is pinned to 3.0.0 in the venv. Keep it.
- **Installed:** torch 2.15 CPU, sb3-contrib 2.9.2, stable-baselines3 2.9.2, gymnasium 0.29.1, matplotlib. `pyproject.toml` has an `rl` extra (`sb3-contrib`, `gymnasium`).
- **Torch threads must be 1** in training and in eval workers. With 2 threads, a predict took 24 ms instead of 2.7 ms because the CPU is shared with the game processes. `train_ppo.py` and `PPOPlayer` already set this.
- **Bot specs split on `:`.** `IL:C:\...` breaks, so always pass **relative** paths (`IL:runs/...`, `PPO:runs/...`). This was the cause of 6 Windows-only failures in `tests/test_players.py`. Fixed there with a `spec_path()` relpath helper.
- **Throughput:** 4 SubprocVecEnv envs give about 600 steps/s vs 3×R and about 125 steps/s vs 3×F (F bots are the cost). Three concurrent runs with 3 envs each: about 100 steps/s each. 300k steps vs F-heavy tables take about 40–47 min.
- **Laptop sleep pauses runs.** Long jobs need the machine awake.

### Code map
- **`catangrip/rl/env.py`: `CatanEnv(opponents, reward="win"|"vp", vp_reward=0.1, stats=(mean,std), production_reward=0.0)`**
  - The agent is always `Color.RED`, seat shuffled by Catanatron. Games are built like `evaluation/harness.py`: `random.seed`/`np.random.seed` from a per-reset `game_seed` drawn from `self.np_random`, BASE map, 10 VP, discard 7.
  - **obs:** `(v1.features(game, RED) - mean) / std` as float32. `mean`/`std` come from an IL checkpoint via `checkpoint_stats(path)` (default `DEFAULT_STATS_CHECKPOINT` = action_balanced). Because Deepro's net normalizes internally with the same stats, the PPO actor after weight copy equals the IL policy exactly.
  - **action:** an index into `catangrip.encoding.actions` (370 actions, robber victims relative), executed with `decode_action`. `action_masks()` uses `legal_mask_for_game`.
  - **Bots** move via `game.play_tick()` until it's RED's decision (`_play_opponents`). `_AgentSeat.decide` raises if ever called.
  - **`opponents`** is a 3-tuple of bot codes, or a list of `((c1,c2,c3), weight)` drawn every reset. `parse_opponent_mix(["F,F,F=0.6", ...])` parses the CLI form.
  - **Rewards:** terminal ±1 (0 if truncated at `TURNS_LIMIT`). `vp` adds `vp_reward × ΔVP` (actual VPs). `production_reward=c` adds `c·(Φ(s′)−Φ(s))` with `Φ = value_production(build_production_features(True)(game, RED), "P0")`, which is F's robber-aware production sum plus a variety bonus, and Φ is forced to 0 at terminal/truncation. The sum over a game is therefore `−c·Φ(s_first_decision)`, a constant (tested). Φ is 0 before the agent's first settlement.
  - **Episode-end `info`:** `won`, `final_vps`, `table` (e.g. `"FFW"`).
- **`catangrip/rl/ppo.py`:**
  - **`new_ppo(env, hidden_size=256, anchored=False, **ppo_kwargs)`:** MaskablePPO with `net_arch=[256,256]`, ReLU (separate actor and critic MLPs), matching Deepro's `PolicyValueNet` encoder (1002→256→256).
  - **`AnchoredPolicy(MaskableActorCriticPolicy)`:** holds a frozen `anchor` MLP (1002→256→256→370). `evaluate_actions` is a copy of sb3's, but returns **−KL(anchor‖current) over legal moves in place of the entropy**. sb3's loss is `policy_loss + ent_coef·(−mean entropy) + vf_coef·value_loss`, so **`ent_coef` becomes the KL coefficient β** and there's no entropy bonus. The anchor is created after `super().__init__`, so it isn't in the optimizer, and `requires_grad=False`. It survives save/load (tested).
  - **`copy_imitation_weights(model, ckpt)`:** encoder → actor MLP **and** critic MLP; policy head → `action_net`; and into the anchor if present. The critic's last layer stays random, because the IL value head predicts a win logit, not a return.
  - **`set_actor_trainable(model, bool)`:** toggles `requires_grad` on `mlp_extractor.policy_net` and `action_net`.
- **`catangrip/rl/player.py`:** `PPOPlayer`, registered as `"PPO"` (imported in `catangrip/evaluation/__init__.py`). Spec: `PPO:<path/to/model.zip>`. It **needs `stats.npz` in the same folder** (written by `train_ppo.py`); checkpoint zips in a run folder work too. Plays greedily (`deterministic=True`) with the legal mask.
- **`scripts/train/train_ppo.py`:**
  - **Flags:** `--run`, `--opponents A B C` or `--opponent-mix "F,F,F=0.6" "F,F,W=0.4"`, `--reward`, `--steps`, `--envs`, `--init <IL ckpt>`, `--stats`, `--critic-warmup N`, `--warmup-lr`, `--lr`, `--ent-coef`, `--clip`, `--kl-coef` (needs `--init`; sets `anchored=True`, `ent_coef=β`), `--production-reward`, `--hidden`, `--seed` (default 0, used for every run below).
  - **Fixed PPO settings:** `n_steps=1024`, `batch_size=512`, `n_epochs=5`, `gamma=0.999`, `gae_lambda=0.95`.
  - **Critic warm-up:** `learn(N)` with the actor frozen at `warmup_lr`, then unfreeze, set `model.lr_schedule = lambda _: lr`, and `learn(steps−N, reset_num_timesteps=False)`.
  - **Writes to `runs/rl/<run>/`:** `model.zip`, `stats.npz`, `progress.csv` (`timesteps,game,table,won,final_vps,win_rate_100,mean_vps_100`), `config.json`, `checkpoint_<k>_steps.zip` at quarters.
- **`scripts/figures/plot_ppo.py`:** plots rolling win rate and VPs from `progress.csv`. `--baseline` draws a horizontal reference line.
- **`tests/test_rl.py` (7 tests):**
  - the env plays legal full games, and rewards sum correctly
  - the IL-init actor's argmax equals the IL argmax
  - the anchor KL is 0 at init and survives save/load
  - the production shaping sums to a constant
  - the opponent mix draws every table
  - the actor freeze leaves the critic trainable
  - a PPO player runs in the harness

  The full suite: 56 passed, 1 skipped.

### Evaluation protocol used
- **Always score through Erick's harness:** `scripts/evaluate/evaluate.py --candidates ... --opponents F --games N --seed S [--out DIR] --workers 7`.
  - **Seeds aren't paired:** game seeds depend on the candidate *string* (`game_seed(base, candidate, opponent, i)`), so different candidates play different games.
  - **Runs are resumable:** results are saved per candidate and seed, and re-running with more `--games` only plays the missing ones.
- **Validation** = `--seed 1000 --out runs/eval_val`, 200 games, used to pick a checkpoint.
- **Test** = `--seed 230`, default out `runs/eval/`. Report the single pre-chosen model there.
- **Caveat on multiple comparisons:** before the final pick, five RL models had been scored on seed-230 test games (default and careful runs, two anchor runs). The chosen production model was picked on seed 1000 only. p = 0.004 survives a ×5 Bonferroni correction (0.02).
- **Greedy vs sampled:** `action_balanced` wins 14% greedily but **8%** sampled at temperature 1 (`IL:<ckpt>:1.0`). Training curves (sampled policy) therefore sit far below the greedy eval. Compare training win rates against 8%, not 14%.

### Experiments (all `--reward vp`, `--init` = action_balanced unless noted, training seed 0)

| Run (`runs/rl/`) | Settings | Training signal | Eval |
|---|---|---|---|
| `scratch_vsR` | no init, 3×R, 150k, lr 3e-4, ent 0.01, 4 envs | wins 34% → 40% | vs R 48% (42–55), 200 games |
| `il_vsR` | init, 3×R, 150k, defaults | 95% → 94% | vs R **91%** (86–94) vs IL 98% (96–99) |
| `il_vsF_naive` | 3×F, 200k, defaults (lr 3e-4, ent 0.01, clip 0.2) | VP ~6 → 4.2 in the first 50k, then recovers | test vs F 10% (8–14), 400 games |
| `il_vsF_careful` | 3×F, 200k, warm-up 30k, lr 3e-5, ent 0, clip 0.1 | 7.0% → 9.0% | test 13% (10–16), 400 |
| `anchor_F_kl0.1` | 3×F, 300k, warm-up 30k, lr 1e-4, β 0.1, 3 envs | FFF 6.0% → 8.7% | val 150k 15%, final 14%; test (150k) 12% (10–15), 800 |
| `anchor_mix_kl0.1` | mix 0.6 FFF / 0.4 FFW, otherwise as above | FFF 7.3% → 8.8% | val 150k 14%, final 11% |
| `anchor_mix_kl0.03` | mix, β 0.03 | FFF 8.3% → 7.7% | val final 16%; test 13% (11–16), 800 |
| `prod_F_kl0.1` | 3×F, β 0.1, **production 1.0**, warm-up 30k, lr 1e-4, 4 envs | FFF **7.3% → 13.0%**, VP 5.19 → 5.65 | val 225k 16% (12–22), final 14% (10–19) |
| **`prod_mix_kl0.03`** | mix 0.6/0.4, β 0.03, **production 1.0**, warm-up 30k, lr 1e-4, 4 envs | FFF 7.8% → 10.8%, VP 5.13 → 5.74 | val 225k 20%, **final 20% (15–26)**; **test 17.7% (15.9–19.6), 1,600 games** |

**IL reference (`action_balanced`):** val 12% (8–17) over 200 games; test 14.0% (12.4–15.8) over 1,600 games, average place 2.75, average VP 5.87. The PPO winner: average place 2.64, average VP 6.15.

**Exact winning command:**
```bash
M=runs/deepro_full_models_20261102_210210_519/action_balanced/best.pt
venv/Scripts/python scripts/train/train_ppo.py --run prod_mix_kl0.03 --opponent-mix "F,F,F=0.6" "F,F,W=0.4" \
  --steps 300000 --envs 4 --init $M --kl-coef 0.03 --production-reward 1.0 --critic-warmup 30000 --lr 1e-4
venv/Scripts/python scripts/evaluate/evaluate.py --candidates IL:$M PPO:runs/rl/prod_mix_kl0.03/model.zip \
  --opponents F --games 1600 --seed 230 --workers 7
```

**Figures** (local, `runs/figures/`):
- `ppo_vsR.png`: scratch vs IL-init
- `ppo_vsF.png`: naive vs careful
- `ppo_shaping_vsF.png`: naive vs anchor vs production-shaped

### Takeaways
1. **An IL init without care is harmful.** A random critic plus a normal learning rate and an entropy bonus drags the actor off the IL policy. Use a critic warm-up plus a KL anchor (or a tiny learning rate) as the baseline for any IL→RL work.
2. **The bottleneck vs F is credit assignment:** about 8% wins, and hundreds of decisions per game. Dense, policy-invariant shaping aimed at the IL model's known weakness (build or settlement placement, per Erick's F-agreement analysis in [`evaluation.md`](evaluation.md)) gave the first real improvement.
3. **The opponent mix's effect isn't isolated.** `prod_mix` beat `prod_F` on validation (20% vs 14–16%), but there's one seed each and the two also differ in β (0.03 vs 0.1). Don't claim the mix helps without a controlled rerun.
4. **Checkpoint choice is noisy.** With 200 validation games, ±5 points is noise. Use ≥800 test games for any claim.

### Open next steps (ranked)
_As of 2026-11-20, steps 1 and 4 below are done on the GNN and CNN; see the update at the top and the [next steps](#next-steps) of PPO on the GNN and CNN._
1. **2–3 training seeds of the winning recipe, 1M+ steps.** Check whether it trends toward 25%.
2. **A controlled ablation:** {mix, F-only} × {β 0.03, 0.1} with production shaping, at least 2 seeds each.
3. **Add more potential terms from F's `base_fn`** (`catanatron/players/value.py`): reachable production at distance 1, buildable nodes. Scale them to about 0.1–0.3 reward per meaningful move. Keep them potential-based.
4. **Start from a better IL model** (encoder v2 with production features, per Erick), or from `bc` for comparison.
5. **Decay β over training,** or lower the sampling temperature.

### Known facts from the wider project (don't rediscover)
- **F and AB looked statistically tied** in the early baseline ([`evaluation.md`](evaluation.md)). *Later results:* over 1,600 games on a fresh seed, `AB` won 34.0% (31.7-36.4%) against 3x `F`, so `AB` is the stronger bot; see [`final_results.md`](final_results.md).
- **1-ply search on the IL value head is much worse than the policy alone:** 15% → 2% vs F. The value can't rank sibling moves (Erick's `catangrip/search/lookahead.py`; reproduced independently).
- **Catanatron's `execute_spectrum` ROLL branch ignores its dice outcomes:** `apply_roll` reads `action_record.result`, not `action.value`, so the 11 outcomes are random rolls. Not fixed upstream.

## PPO on the GNN and CNN

*Ben Nguyen.*

**Runs:** 2026-11-19/20 on 32- and 64-vCPU GPU machines, plus one test batch on the laptop.

**Question.** Can RL fine-tuning push our best network clearly past `F`, and on to `AlphaBeta` (`AB`)? The network is Erik's GNN: 23.5% alone vs 3x `F`, and 30.1% inside one-move search `LA`.

**Goals** (4-player, 95% Wilson CIs, at least 1,600 held-out test games each):
1. **Final agent:** a CI entirely above 25% against 3x `AB`, as well as against 3x `F`.
2. **RL's own contribution:**
   - the fine-tuned GNN beats the GNN it started from, both alone (`IL:`) and inside search (`LA:`);
   - the network alone has a CI above 25% vs 3x `F`.

**Both goals are met.**

### Results

**Summary.** Each row is a final model, chosen before any test game. Unless noted, each row is 1,600 games on test seed 231.

| Agent | vs 3x `F` | vs 3x `AB` |
|---|---|---|
| GNN alone (Erik, imitation) | 23.5% (21.5-25.6) | not tested |
| GNN + one-move search (Erik) | 30.1% (27.9-32.4) | 21.1% (19.1-23.1) |
| **GNN after PPO, alone** | **29.8% (27.6-32.0)** (second training seed: 29.3%) | not tested |
| **GNN after PPO + one-move search** | **37.7% (35.4-40.1)** (second training seed: 36.9%) | **27.0% (25.5-28.6)**, 3,200 games |
| CNN alone (Erick, imitation) | 20.3% (18.4-22.4) | not tested |
| CNN + one-move search | 26.3% (24.2-28.5) | not tested |
| CNN after PPO, alone | 27.5% (25.4-29.7) | not tested |
| CNN after PPO + one-move search | 34.0% (31.7-36.4) | not tested |
| **Round 2: V3 (PPO, KL 0.01) + turn search `TS:…:0.25:8:3`** | **46.9% (44.4-49.3)**, seed 233 | **35.6% (34.0-37.3)**, 3,200 games, seed 233 |

The round 2 row is the current best agent. It's covered in [Round 2 results](#round-2-results-2026-11-20). [Round 3](#round-3-results-2026-11-21-the-table-sweep) played it at all 35 mixes of `R, W, VP, F, AB`. At 24 of the 25 tables with an `F` or `AB`, it beats both `AB` and `F` playing from the same seat by more than chance; at the 25th (`R+W+F`) it's still ahead of both.

1. **PPO-fine-tuned networks beat `F` without search:** the GNN gets 29.8% and the CNN 27.5%, each with its CI above 25%.
2. **Search on the PPO-fine-tuned GNN beats both `F` (37.7%) and `AB` (27.0%)**, each with its CI entirely above 25%.
3. **The recipe repeats:**
   - A second training seed (run B) lands within a point of run A.
   - The same recipe on the CNN (run E) gives a gain of the same size: about +7 points, both alone and inside search.

#### Exact counts vs 3x `F`

Seed 231, 1,600 games each.

| Agent | Wins | Win rate (95% CI) | Avg place | Avg VPs |
|---|---|---|---|---|
| GNN alone, before RL | 376 | 23.5% (21.5%-25.6%) | 2.41 | 6.70 |
| GNN + search, before RL | 482 | 30.1% (27.9%-32.4%) | 2.24 | 7.00 |
| A: GNN after PPO, alone | 476 | 29.8% (27.6%-32.0%) | 2.26 | 7.06 |
| A: GNN after PPO + search | 603 | 37.7% (35.4%-40.1%) | 2.09 | 7.50 |
| B: GNN after PPO, alone | 469 | 29.3% (27.1%-31.6%) | 2.27 | 7.06 |
| B: GNN after PPO + search | 590 | 36.9% (34.5%-39.3%) | 2.10 | 7.47 |
| CNN alone, before RL | 325 | 20.3% (18.4%-22.4%) | 2.54 | |
| CNN + search, before RL | 421 | 26.3% (24.2%-28.5%) | 2.36 | |
| E: CNN after PPO, alone | 440 | 27.5% (25.4%-29.7%) | 2.29 | |
| E: CNN after PPO + search | 544 | 34.0% (31.7%-36.4%) | 2.17 | |

**Gains over the starting network** (two-proportion z-test):

| Network | Alone | Inside search |
|---|---|---|
| GNN | +6.2 points (z = 4.0) | +7.6 points (z = 4.5) |
| CNN | +7.2 points (z = 4.8) | +7.7 points (z = 4.7) |

#### vs 3x `AB`

These are the first results of any of our agents against `AB`. Only run A's final model was tested, and only inside search.

| Agent | Seed | Wins | Win rate (95% CI) | Avg place | Avg VPs |
|---|---|---|---|---|---|
| GNN + search, before RL | 231 | 337 / 1,600 | 21.1% (19.1%-23.1%) | 2.47 | 6.52 |
| A: GNN after PPO + search | 231 | 428 / 1,600 | 26.8% (24.6%-29.0%) | 2.29 | 6.90 |
| A: GNN after PPO + search | 232 (laptop) | 436 / 1,600 | 27.3% (25.1%-29.5%) | | |
| **A: pooled** | | **864 / 3,200** | **27.0% (25.5%-28.6%)** | | |

- **RL adds 5.7 points against `AB`** (z ≈ 3.8). It turns a clear loss into a win.
- **The pooled CI is entirely above 25%:** z = 2.61, one-sided p ≈ 0.005.
- **Why there are two batches:** after the first batch, the lower end of the interval was just under 25%. So the same model played 1,600 more games on a new seed (232), on the laptop (Windows, Python 3.13, 7 workers). Source: `runs/eval/ab_seed232/summary.csv`.
- **Caveats:**
  - No other model or setting was tried against `AB`, so there is no selection across models.
  - Adding a second batch after seeing the first is a mild form of optional stopping. Both batches agree.
- **Not yet tested against `AB` at this point:** run A alone, run B, and the CNN after PPO. Round 2's phase 1 then tested all three (run B + search 28.6%, the CNN + search 25.5%, run A alone 23.0%): see [Round 2 results](#round-2-results-2026-11-20).

#### Training curve

Run B, sampled policy, `F,F,F` tables only, in blocks of 2,000 games:
- Wins went from 20.0% to about 26%, with a peak block of 27.4%.
- Final VPs went from 6.24 to about 6.85.

The rise is steady, not a lucky last checkpoint.

**The training numbers understate the test numbers.** Training samples moves at temperature 1, while testing plays greedily (the most likely move). Compare the training curve only to itself.

### Method

`scripts/train/train_ppo.py --init <imitation checkpoint>` trains the imitation network itself with PPO, through `catangrip/rl/net_policy.py` (`ImitationNetPolicy`). It works for any architecture `build_model` knows (GNN, CNN, MLP), and is used automatically when `--init` is a GNN or CNN checkpoint.

- **Observations:** raw `v1.features` (`CatanEnv(raw_observations=True)`). The GNN and CNN normalize them internally.
- **Actor:** the network's 370 move logits, masked to the legal moves.
- **Critic:** `scale * (2 sigmoid(win logit) - 1) + offset`, on the network's own value head, so it starts from the imitation value rather than from random.
- **KL anchor:** `--kl-coef β` penalizes KL(starting network ‖ current) over the legal moves. As in the MLP version, it takes the place of the entropy bonus: sb3's `ent_coef` becomes β.
- **Critic warm-up:** `--critic-warmup N` trains only the value head, plus the critic's scale and offset, for the first N steps.
- **Rewards:** win/loss ±1, 0.1 per VP, and potential-based production shaping (`--production-reward 1.0`), which first worked for the MLP ([PPO on the MLP](#ppo-on-the-mlp-technical-record)).
- **Opponents:** 85% `F,F,F` and 15% `F,F,W` tables. `AB` was planned for 25% of the training tables, then dropped as too slow (see "Lessons").
- **Settings:**
  - KL 0.03, critic warm-up 30k, lr 1e-4
  - `n_steps` 1024 per env, batch 2048, 5 epochs
  - γ 0.999, λ 0.95
  - 2M steps, updates on the GPU (`--device cuda`)
- **Outputs, written to `--out`:**
  - `policy.pt` at the end, and `policy_<steps>.pt` every `--save-every` steps. These use the imitation checkpoint format, so `IL:`, `LA:` and `TS:` play the fine-tuned network unchanged.
  - `latest.zip`, for `--resume`.
  - `progress.csv`, one row per training game.
- **Test protocol, decided before training:**
  - The final model of each run is scored: `policy.pt`, or the last `policy_<steps>.pt` if the time limit stops training first. No checkpoint selection.
  - Seed 231, 1,600 games per candidate.
  - The starting network is scored in the same job, both alone and with search.
- **Tests:** `tests/test_rl.py` checks four things:
  - raw observations equal `v1.features`;
  - the PPO policy starts with exactly the GNN's moves and value, with KL 0;
  - the warm-up freezes everything but the critic;
  - the exported checkpoint is the same network, and plays as `IL:` and `LA:` in the harness.

#### Reproducing run A

Run A trains and then tests:

```bash
G=models/gnn_imitation/best.pt
C=runs/gnn_ppo_A
python scripts/train/train_ppo.py --run gnn_ppo_A --out $C --resume --init $G --opponent-mix F,F,F=0.85 F,F,W=0.15 --kl-coef 0.03 --production-reward 1.0 --critic-warmup 30000 --lr 1e-4 --envs 48 --batch-size 2048 --device cuda --steps 2000000 --save-every 100000
P=$C/policy.pt
python scripts/evaluate/evaluate.py --candidates IL:$G IL:$P LA:$G:0.25 LA:$P:0.25 --opponents F --games 1600 --seed 231 --out-dir $C/eval_F
python scripts/evaluate/evaluate.py --candidates LA:$G:0.25 LA:$P:0.25 --opponents AB --games 1600 --seed 231 --out-dir $C/eval_AB
```

- **Run B:** `--seed 1 --envs 24` on a 32-vCPU GPU machine, testing only the PPO candidates.
- **Run E:** `G=runs/board_vs_gnn_il_f4_v1/cnn/best.pt`, otherwise like B.

The laptop `AB` batch took about 8 h, with the laptop kept awake:

```powershell
venv\Scripts\python scripts/evaluate/evaluate.py --candidates LA:models/ppo_run_a/policy.pt:0.25 --opponents AB --games 1600 --seed 232 --workers 7 --out-dir runs/eval/ab_seed232
```

#### Where the models are

| Run | Final model |
|---|---|
| A (GNN, seed 0) | `models/ppo_run_a/policy.pt` |
| B (GNN, seed 1) | not published |
| E (CNN) | not published |

Each `policy.pt` is about 1.6 MB. The imitation GNN that runs A and B start from is published at `models/gnn_imitation/best.pt`.

### Measured speed

**Laptop** (one process, CPU):

| Item | Speed |
|---|---|
| Agent steps vs `F,F,F` (GNN playing) | 57 per second |
| Agent steps vs `F,F,AB` | 14 per second (`AB` costs about 4x) |
| Agent steps vs `F,F,W` | 54 per second |
| GNN forward, batch 48, 1 thread | 45 ms |
| GNN forward + backward, batch 256, 8 threads | 608 samples/s. This is the laptop's bottleneck; a GPU removes it |
| Smoke run: 6 envs, 9k steps | 39 steps/s overall |

**Training throughput on GPU machines:**

| Machine | Envs | Tables | Steps/s | 2M steps |
|---|---|---|---|---|
| 64 vCPU + GPU | 48 | `F` only | about 510 | 66 min |
| 32 vCPU + GPU | 24 | `F` only | about 350 | 97 min (GNN), 109 min (CNN) |
| 64 vCPU + GPU | 48 | 25% `F,F,AB` | 73 | not attempted |

**Testing against `AB`:** 1,600 `LA:` games against 3x `AB` take about 8 h on 7 laptop workers, and about 1 h on 64 vCPU.

### Lessons

**`AB` tables slow training about 6x, so training used `F` tables only.**
- **The cause:** sb3's `SubprocVecEnv` steps every game in lockstep, so each step waits for the slowest game. A table with an `AB` bot sometimes waits a long time for AlphaBeta's 2-move search.
- **Measured on the laptop** (8 envs, random legal moves): 251 agent steps/s on `F`-only tables (85% `F,F,F` / 15% `F,F,W`), and 42 steps/s with 25% `F,F,AB` tables added. On the 64-vCPU machine, a test run got 73 steps/s, against about 510 without `AB`.
- **What changed:**
  - A, B and E train on `F` tables only, and are *tested* against `AB`.
  - A planned `AB`-focused training run (D) was dropped: it would have cost about 6x as much for the same number of steps.
- **The `F` training still carried over:** it improved the result against `AB` by 5.7 points.
- **How `AB` could come back into training:** asynchronous environments, or one process per `AB` table.

### Round 2: protocol

**What it does.** One job runs five phases. Each phase only starts after the one before it ends. The inputs are the final models A, B and E from the first round.

| Phase | What | Games |
|---|---|---|
| 1. Replicate | `LA:B:0.25`, `LA:E:0.25`, `IL:A`, `IL:E` vs 3x `AB`, seed 231 | 1,600 each |
| 2. Train | Three PPO variants from A, 2M steps each, 48 envs:<br>V1 same recipe (longer training)<br>V2 adds tables with frozen copies of A (`F,F,IL:A`, `F,IL:A,IL:A`)<br>V3 KL 0.01, lr 2e-4 | |
| 3a. Choose policy | `LA:<P>:0.25` for P in {A, V1, V2, V3}, seed 1000 | 800 vs `AB`, 1,600 vs `F` |
| 3b. Choose search | for the chosen P: `LA` priors 0.1, 0.5, 1; `LA` with Erik's GNN as the value; `TS:…:3:2`; `TS:…:8:3`; seed 1000 | 800 vs `AB`, 1,600 vs `F` |
| 4. Test | the chosen agent vs 3x `AB` and 3x `F`, plus `LA:A:0.25` vs 3x `AB` as the same-seed reference, seed 233 | 3,200 vs `AB`, 1,600 vs `F`, reference 1,600 |
| 5. Mixed tables | `F+AB+W`, `AB+AB+F`, `F+F+AB`, `F+W+R`, 3x `W`, 3x `R`, seed 233. The references `LA:A:0.25`, `F` and `AB` sit in the same seat | agent 1,600 per table, references 800 |

**Selection rule, fixed before any game:** the highest validation win rate vs `AB`. Ties go to the higher win rate vs `F`. `scripts/evaluate/pick_best.py` applies it inside the job. The test (phase 4) uses a fresh seed, and its game count is fixed in advance.

**Mixed tables.** `scripts/evaluate/evaluate.py --opponents F+AB+W` seats one bot of each kind. At a mixed table, 25% isn't the even mark. So we compare the agent with `F` and `AB` playing the same tables.

**Code added for it:**
- `+` tables in `catangrip/evaluation/harness.py`;
- `--no-play`, which summarizes saved games after a timeout;
- our own players (`IL:`, `LA:`) allowed at training tables, in `CatanEnv`;
- `scripts/evaluate/pick_best.py`.

### Round 2 results (2026-11-20)

**The job** ran 11:43–19:20 PT on a 64-vCPU GPU machine. **Every step exited 0,** except the two phase 5 evaluations, which hit their 30-minute timeouts (see lesson 3).

**Headline.** The pre-registered final agent is `TS:<V3>:0.25:8:3`. It wins **35.6% (34.0-37.3%) vs 3x `AB`** over 3,200 fresh games, against 27.1% for the round 1 agent on the same seed (z = 5.9). It wins **46.9% (44.4-49.3%) vs 3x `F`**, against 35.1% (z = 6.8). At every mixed table with real opponents, it beats `F` and `AB` sitting in the same seat.

#### Phase 1: replication vs 3x `AB` (seed 231, 1,600 games each)

| Agent | Win rate (95% CI) | Wins | Avg place |
|---|---|---|---|
| Run B (GNN, second training seed) + `LA:0.25` | **28.6% (26.5-30.9)** | 458 | 2.27 |
| Run E (CNN) + `LA:0.25` | 25.5% (23.4-27.7) | 408 | 2.36 |
| Run A alone (`IL:`) | 23.0% (21.0-25.1) | 368 | 2.41 |
| Run E alone (`IL:`) | 22.2% (20.3-24.3) | 356 | 2.44 |

- **The `AB` result repeats with a second training seed:** run B is above 25% with z = 3.3.
- **The CNN with search only ties `AB`.**
- **Without search, neither PPO network beats `AB`.** Against `F`, both did.

#### Phase 2–3a: which PPO change helps (validation seed 1000, each with `LA:…:0.25`)

| Policy | Change from run A's recipe | vs 3x `AB` (800) | vs 3x `F` (1,600) |
|---|---|---|---|
| A | (the starting point) | 23.4% (20.6-26.4) | 38.2% (35.8-40.6) |
| V1 | 2M more steps, same settings | 28.1% (25.1-31.3) | 35.3% (33.0-37.7) |
| V2 | adds tables with frozen copies of A | 27.4% (24.4-30.6) | 38.8% (36.4-41.2) |
| **V3** | **KL 0.01 (was 0.03), lr 2e-4 (was 1e-4)** | **35.0% (31.8-38.4)** | **45.2% (42.8-47.6)** |

- **A looser anchor (to run A's policy, V3's starting point), together with a faster learning rate, is what helps.** V3 changed both at once, so the two effects can't be separated. V3 beats A by 11.6 points vs `AB` (z = 5.1) and by 7.0 points vs `F` (z = 4.0).
- **Training longer (V1) and self-play opponents (V2) gain a few points vs `AB` and nothing vs `F`.**
- **V3's training curve already showed this:** win rates of 0.36–0.42 per 100 games near the end, against 0.27–0.34 for V1.

#### Phase 3b: search setting for V3 (validation seed 1000)

| Search | vs 3x `AB` (800) | vs 3x `F` (1,600) |
|---|---|---|
| `LA:V3:0.1` | 35.4% | 47.1% |
| `LA:V3:0.25` (from 3a) | 35.0% | 45.2% |
| `LA:V3:0.5` | 30.4% | 45.6% |
| `LA:V3:1` | 33.1% | 39.6% |
| `LA:V3:0.25` + Erik's GNN as value | 35.6% | 43.9% |
| `TS:V3:0.25:3:2` | 35.6% | 44.1% |
| **`TS:V3:0.25:8:3`** (chosen) | **39.1% (35.8-42.5)** | 45.6% |

The rule picked `TS:…:8:3`. Its margin over the one-move settings, about 4 points on 800 games, is within noise. Most of round 2's gain comes from V3 itself.

#### Phase 4: final test (fresh seed 233, game counts fixed in advance)

| Agent | vs 3x `AB` | vs 3x `F` (1,600) |
|---|---|---|
| **`TS:V3:0.25:8:3`** | **35.6% (34.0-37.3)**, 1,139/3,200, avg place 2.22 | **46.9% (44.4-49.3)**, 750 wins, avg place 1.97 |
| `LA:A:0.25` (the round 1 agent) | 27.1% (25.0-29.4), 434/1,600 | 35.1% (32.8-37.4), 561 wins |

- **The round 1 agent replicates on new games:** 27.1% here, 27.0% then.
- **The final agent scored 3.5 points below its validation number** (39.1% → 35.6%), the usual winner's curse from choosing the best of seven.

#### Phase 5: mixed tables (seed 233)

Win rate of each player in the same seat, against the same kind of table.

| Table | **Final agent** | `LA:A:0.25` | `AB` | `F` | Edge over `AB` (z) |
|---|---|---|---|---|---|
| `F+AB+W` | **46.6%** (43.3-49.9) | 39.9% | 36.9% | 29.6% | +9.7 (3.8) |
| `AB+AB+F` | **39.8%** (36.7-43.0) | 30.9% | 29.6% | 21.7% | +10.2 (4.1) |
| `F+F+AB` | **42.5%** (39.3-45.8) | 32.2% | 29.4% | 20.3% | +13.1 (5.2) |
| `F+W+R` | **66.6%** (63.5-69.6) | 60.6% | 58.2% | 51.4% | +8.4 (3.4) |
| 3x `W` | 98.9% | 99.1% | 98.8% | 97.9% | (saturated) |
| 3x `R` | 99.9% | 100% | 100% | 99.8% | (saturated) |

- **Games played:** the final agent got about 900 games per table, and the references about 650 (see lesson 3).
- **At all four informative tables,** the final agent beats `AB` in the same seat by 8–13 points, beats `F` by 15–22 points (z = 6.0–9.1), and beats the round 1 agent (z = 2.5–4.1).
- **Against 3x `W` or 3x `R`,** everyone wins about 99%.

#### Where the round 2 models are
- **V3** is published at `models/ppo_v3/policy.pt`. V1 and V2 are not published.
- **The final agent:** `TS:models/ppo_v3/policy.pt:0.25:8:3`. A cheaper near-equal option is `LA:models/ppo_v3/policy.pt:0.25`.
- **Reproducing V3:**

  ```bash
  python scripts/train/train_ppo.py --run r2_V3 --out runs/r2_V3 --init models/ppo_run_a/policy.pt --reward vp --production-reward 1.0 \
      --critic-warmup 30000 --envs 48 --n-steps 1024 --batch-size 2048 --steps 2000000 --save-every 100000 \
      --device auto --opponent-mix "F,F,F=0.85" "F,F,W=0.15" --kl-coef 0.01 --lr 2e-4
  ```

#### Round 2 lessons
1. **The KL anchor and learning rate together were the main limit.** At β = 0.03 and lr 1e-4, more training (V1) barely helped. At β = 0.01 with lr 2e-4 (V3), PPO gained about 7–12 points. V3 changed both settings at once, so we can't say which one mattered. Note that the anchor is the network training starts from (`--init`): run A's policy for V3, not the imitation GNN. Testing each change alone, and an even looser anchor, are the obvious next tests.
2. **Choosing among many candidates inflates the winner.** Validation said 39.1%, the fresh test 35.6%. This is why the test used a separate seed and a fixed game count.
3. **Turn search (`TS:…:8:3`) costs about 16 CPU-seconds per game,** on top of the bots. An `AB` seat costs about 8. Phase 5 was planned with one-move-search speeds, so both of its steps hit their 30-minute timeouts, at about 900 and 650 games per table. Because `evaluate.py` shuffles its tasks, a timeout still leaves every table evenly sampled.
4. **Phase 1 used about 54 minutes and each 2M-step PPO run about 64–67 minutes** on the 64-vCPU GPU machine. The opponent tables with `IL:A` (V2) didn't slow training.

### Round 3: the table sweep (protocol)

**Question.** Does round 2's agent beat every mix of skill levels, not just 3 copies of one bot?

**Tables:** every 3-bot combination of `R, W, VP, F, AB`, 35 tables. Seat order doesn't matter, because Catanatron shuffles the seats every game.

**Candidates:**
- `TS:V3:0.25:8:3`, the final agent;
- `LA:V3:0.25`, the same policy with one-move search;
- `AB` and `F`, the fair baseline in the same seat.

**Games** (seed 234):
- 600 per cell at the 25 tables with an `F` or `AB`;
- 200 per cell at the 10 weak tables (only `R`, `W` and `VP`).

**Report:** `python scripts/evaluate/table_report.py R3/strong/summary.csv R3/weak/summary.csv --refs AB F`. It gives:
- each table's win rates and the agent's edge over each reference, with z-tests;
- pooled rows over all tables, over tables grouped by the number of `AB`s, and over the weak tables.

### Round 3 results (2026-11-21): the table sweep

**The job** ran on a 64-vCPU GPU machine. Both steps exited 0 with every game played. The strong tables took 14,211 s, the weak tables 880 s.

**Headline.** At the 25 tables with an `F` or `AB`, the final agent wins **54.0%** (8,100 of 15,000 games). From the same seat, `AB` wins 43.7% and `F` 36.3%. That's **+10.3 points over `AB` (z = 17.9) and +17.7 over `F` (z = 30.7)**. At **24 of those 25 tables, it beats both on its own** (z > 1.96).

| Group (pooled) | Final agent `TS:V3:0.25:8:3` | `LA:V3:0.25` | `AB` in the same seat | `F` in the same seat | Edge over `AB` (z) |
|---|---|---|---|---|---|
| No `AB`, with `F` (10 tables) | **59.2%** | 57.7% | 50.4% | 42.5% | +8.8 (9.7) |
| 1 `AB` (10 tables) | **55.2%** | 53.7% | 43.4% | 36.9% | +11.8 (13.0) |
| 2 `AB` (4 tables) | **42.5%** | 40.2% | 32.4% | 24.5% | +10.2 (7.3) |
| 3x `AB` | **35.3%** | 36.0% | 24.0% | 16.3% | +11.3 (4.3) |
| Weak (`R`, `W`, `VP` only; 10 tables, 200 games each) | 99.6% | 99.6% | 99.6% | 98.8% | +0.0 (0.2) |

**Per table** (600 games per cell):

| Table | Final agent | `AB` | `F` | Edge over `AB` (z) |
|---|---|---|---|---|
| `R+R+F` | 67.8% | 55.8% | 53.2% | +12.0 (4.3) |
| `R+VP+F` | 65.3% | 56.7% | 47.0% | +8.7 (3.1) |
| `R+W+F` | 63.8% | 58.8% | 46.5% | +5.0 (**1.8**) |
| `VP+VP+F` | 65.7% | 58.3% | 50.2% | +7.3 (2.6) |
| `W+VP+F` | 62.2% | 55.5% | 47.7% | +6.7 (2.3) |
| `W+W+F` | 68.8% | 59.7% | 47.2% | +9.2 (3.3) |
| `R+F+F` | 52.3% | 42.3% | 33.5% | +10.0 (3.5) |
| `VP+F+F` | 50.3% | 40.7% | 36.8% | +9.7 (3.4) |
| `W+F+F` | 54.2% | 41.5% | 34.2% | +12.7 (4.4) |
| 3x `F` | 41.5% | 34.8% | 29.2% | +6.7 (2.4) |
| `R+R+AB` | 60.5% | 49.3% | 42.8% | +11.2 (3.9) |
| `R+VP+AB` | 61.7% | 48.8% | 41.8% | +12.8 (4.5) |
| `R+W+AB` | 57.3% | 48.5% | 44.3% | +8.8 (3.1) |
| `VP+VP+AB` | 61.3% | 48.7% | 39.2% | +12.7 (4.4) |
| `W+VP+AB` | 58.3% | 48.0% | 49.3% | +10.3 (3.6) |
| `W+W+AB` | 57.3% | 48.0% | 40.7% | +9.3 (3.2) |
| `R+F+AB` | 50.2% | 40.3% | 27.2% | +9.8 (3.4) |
| `VP+F+AB` | 50.2% | 34.7% | 29.3% | +15.5 (5.4) |
| `W+F+AB` | 48.7% | 37.7% | 29.7% | +11.0 (3.8) |
| `F+F+AB` | 47.0% | 30.2% | 24.5% | +16.8 (6.0) |
| `R+AB+AB` | 41.7% | 34.0% | 27.7% | +7.7 (2.7) |
| `VP+AB+AB` | 41.2% | 34.8% | 25.8% | +6.3 (2.3) |
| `W+AB+AB` | 44.3% | 33.7% | 25.3% | +10.7 (3.8) |
| `F+AB+AB` | 43.0% | 27.0% | 19.2% | +16.0 (5.8) |
| 3x `AB` | 35.3% | 24.0% | 16.3% | +11.3 (4.3) |

**What it shows:**
1. **The edge doesn't shrink as tables get stronger.** It's +9 to +12 points over `AB` with zero, one, two or three `AB`s at the table. Against `F` in the same seat, the edge is +9.0 to +23.8 points at the 25 tables with an `F` or `AB` (smallest at `W+VP+AB`, largest at `F+AB+AB`), more than chance at every one.
2. **The 3x `AB` result replicates a third time:** 35.3%, against 35.6% in round 2's test.
3. **3x `F` came in lower than round 2:** 41.5% (37.6–45.5%), against 46.9% (44.4–49.3%). The intervals barely overlap. It still leads `F` in the same seat by 12 points. The 1,600-game round 2 number is the better estimate.
4. **The deeper search helps a little:** `TS` wins 54.0%, `LA` 52.4% at the 25 tables, +1.6 points (z = 2.8), on fresh games. The cost: about 24 s per game against about 10 s, with the bots' time included.
5. **The weak tables can't separate anyone.** Every candidate wins 99–100% there.

### Next steps

1. **A second seed of the V3 recipe,** and a looser KL (for example 0.003).
2. **`AB` in training,** with asynchronous environments.
