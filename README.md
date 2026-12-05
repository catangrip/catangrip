# CatanGRIP

![A Catan move, the board, and the state vector the networks read](docs/figures/catan_banner.png)

**Catan Graph Network, Reinforcement Learning, Imitation-Based Problem Solving.** A deep learning
agent for four-player *Settlers of Catan* that beats the strongest bots of the open-source
[Catanatron](https://github.com/bcollazo/catanatron) simulator.

Erik Kizior, Ben Nguyen, Deepro Pasha, Erick Rodriguez (Stanford University, CS230: Deep Learning Fall 2026)

📄 [Paper](docs/catangrip_paper.pdf) · 🖼️ [Poster](docs/catangrip_poster.pdf) · 📚 [Experiment docs](docs/README.md)

| Agent | vs 3x `F` | vs 3x `AB` |
|---|---|---|
| Catanatron's `ValueFunctionPlayer` (`F`) | 26.6% | 15.2% |
| Catanatron's `AlphaBetaPlayer` (`AB`) | 34.0% | 26.4% |
| **CatanGRIP** | **45.1%** (42.6–47.5%) | **38.8%** (36.4–41.2%) |

Win rates in 4-player games against three copies of each bot, 1,600 new games per cell. 25% is even
strength.


## How it works

Catan is hard for classical game engines: every turn starts with a dice roll, opponents' cards are
hidden, and with four players the game is neither two-sided nor zero-sum. CatanGRIP builds a player in
three stages, all on one network:

1. **Imitation.** A graph neural network over the board's 54 intersections learns to copy Catanatron's
   `ValueFunctionPlayer` (`F`) from 40,000 simulated games. It outputs a policy over the 370 moves and
   the mover's probability of winning (a value). Alone it plays close to `F`.
2. **Reinforcement learning.** Proximal policy optimization (PPO) fine-tunes the same network by
   playing against the bots, with a KL penalty that keeps it close to the policy it starts from. This
   is the largest single gain: from 23.2% to 41.2% against three `F` bots.
3. **Turn search.** A short search over the rest of the agent's own turn (for example, trade then
   build) uses the policy to pick candidate moves and the value to compare where they lead. It never
   models dice or opponents, and it adds the most against the stronger `AlphaBeta` bot.

A value trained only on game outcomes learns who is ahead but not which move helps, so on its own it
chooses poor moves; the policy prior in the search removes the bad moves and leaves the value to rank a
few plausible ones.

![Win rate of each stage against three F and three AB bots](docs/figures/stages.png)

| Agent | vs 3x `F` | vs 3x `AB` |
|---|---|---|
| Imitation GNN | 23.2% | 17.4% |
| + one-move search | 31.6% | 22.2% |
| + turn search | 36.7% | 25.1% |
| Imitation GNN + PPO | 41.2% | 28.2% |
| + one-move search | 43.9% | 32.4% |
| **+ turn search (CatanGRIP)** | **45.1%** | **38.8%** |

All cells are 1,600 games on one seed that no development run used, with every setting fixed in
advance; the paper has the intervals, a second PPO training seed, and the development experiments. At
every one of the 25 tables of three built-in bots that include an `F` or `AB`, the agent wins more
often than `AB` playing the same seat (significantly at 24):

<p>
  <img src="docs/figures/tables.png" alt="The final agent's lead over AB at each table" width="49%">
  <img src="docs/figures/training.png" alt="Test win rate during PPO" width="49%">
</p>

## Setup

Python 3.12 or newer (on 3.11, Catanatron's games aren't reproducible from their seeds).

```bash
git clone --recurse-submodules https://github.com/catangrip/catangrip.git
cd catangrip
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -e "./catanatron[gym]" -e ".[dev]"   # Catanatron, CatanGRIP, tests and figures
pip install -e ".[rl]"                            # optional: PPO training (sb3-contrib)
python -m pytest tests -q                         # about a minute
```

## Play

`scripts/evaluate/evaluate.py` plays complete games against three copies of each opponent and prints
win rates with 95% Wilson intervals. Players are named by bot code:

| Code | Player |
|---|---|
| `TS:models/ppo_v3/policy.pt:0.25:8:3` | **CatanGRIP**: turn search on the PPO network |
| `LA:<checkpoint>:0.25` | one-move lookahead: value after each move + 0.25 × log policy |
| `IL:<checkpoint>` | the network alone, playing its most likely move |
| `F`, `AB`, `W`, `R`, `VP` | Catanatron's ValueFunction, AlphaBeta, WeightedRandom, Random and VictoryPoint bots |

```bash
python scripts/evaluate/evaluate.py --candidates TS:models/ppo_v3/policy.pt:0.25:8:3 IL:models/ppo_v3/policy.pt \
    --opponents F AB --games 100
```

Turn search takes about 13 s per game per CPU against `F`; games against `AB` take 30–45 s, mostly
`AB`'s own search. The script uses every core by default (`--workers`). Mixed tables are written with
`+`, e.g. `--opponents F+AB+W`.

The four published networks are in [`models/`](models/README.md): the imitation GNN, PPO run A, and
PPO V3 with two training seeds.

## Reproduce the paper's results

Every number in the paper comes from records in [`results/`](results/README.md), and
`python scripts/figures/report_figures.py` redraws the figures from them. The main table:

```bash
G=models/gnn_imitation/best.pt; V=models/ppo_v3/policy.pt
python scripts/evaluate/evaluate.py --candidates IL:$G LA:$G:0.25 TS:$G:0.25:8:3 IL:$V LA:$V:0.25 TS:$V:0.25:8:3 F AB \
    --opponents F AB --games 1600 --seed 235 --out-dir runs/eval/final_table
```

This is about 25,600 games, or 2.5 hours on 64 CPUs. The harness seeds each game from the candidate's
name, which includes its checkpoint path, and the paper's games were played from the paths of the
training machine. So a rerun plays different games and agrees within the confidence intervals (about
±2.4 points). Each recorded game can also be replayed move for move from its seed:
[`results/README.md`](results/README.md#replaying-a-game-exactly) shows how.

## Train from scratch

Each step's settings and results are in the docs and model cards.

```bash
# 1. Data: 40,000 games of four F bots, about 13.2M moves and 28 GB (about 3 h on 32 cores)
python scripts/data/generate_dataset.py configs/datasets/il_f4_v2.toml

# 2. Imitation: the GNN (about 22 min per epoch on one L4 GPU; see models/gnn_imitation/)
python scripts/train/train_imitation.py data/raw/il_f4_v2 --architecture gnn --hidden-size 128 \
    --num-layers 4 --policy-strategy action_balanced --value-target win --epochs 10 --seed 230

# 3. PPO, two stages of 2M steps (about 66 min each on 64 CPUs and one GPU; see models/ppo_*/)
python scripts/train/train_ppo.py --run ppo_run_a --init runs/<imitation run>/best.pt \
    --opponent-mix "F,F,F=0.85" "F,F,W=0.15" --kl-coef 0.03 --production-reward 1.0 \
    --critic-warmup 30000 --lr 1e-4 --envs 48 --batch-size 2048 --steps 2000000 --save-every 100000
python scripts/train/train_ppo.py --run ppo_v3 --init runs/rl/ppo_run_a/policy.pt --reward vp \
    --production-reward 1.0 --critic-warmup 30000 --envs 48 --n-steps 1024 --batch-size 2048 \
    --steps 2000000 --save-every 100000 --opponent-mix "F,F,F=0.85" "F,F,W=0.15" --kl-coef 0.01 --lr 2e-4
```

Smaller datasets for quick experiments are in `configs/datasets/` (`pilot_4p` takes about a minute).

## Repository layout

```
catangrip/                the Python package
  encoding/               what every model sees and does: v1.py (1,002 state features from the mover's
                          view, no hidden information), actions.py (the 370 moves), board.py (board tensor)
  imitation/              networks and training: gnn.py, cnn.py, model.py (MLP, losses, checkpoints),
                          data.py (dataset reader), train.py (training loop)
  search/                 lookahead.py (LA), turn_search.py (TS), value_player.py (value only)
  rl/                     env.py (Gym environment vs 3 bots), ppo.py and net_policy.py (PPO on our
                          networks), player.py
  value/                  training a value network on its own
  evaluation/             harness.py (games and Wilson intervals), players.py (IL), agreement.py
scripts/
  data/                   generate_dataset.py, inspect_dataset.py
  train/                  train_imitation.py, train_ppo.py, train_value.py
  evaluate/               evaluate.py, agreement_with_f.py, accuracy_by_move_type.py, pick_best.py, table_report.py
  figures/                report_figures.py, plot_ppo.py
configs/datasets/         one TOML file per dataset version
models/                   the published checkpoints, with model cards
results/                  the raw evaluation records behind the paper
docs/                     paper, poster, figures, and one experiment doc per topic
tests/                    unit tests (pytest)
catanatron/               the Catanatron simulator (git submodule)
```

## Authors and contributions

The team worked on two tracks, imitation with search and reinforcement learning, sharing one
simulator, encoding and evaluation harness.

- **Erik Kizior:** the state encoding and dataset generation, the GNN and its training, the search
  prior and turn search, the value-for-search experiments, the final evaluation table and the second
  PPO seed, and the paper's figures.
- **Ben Nguyen:** the RL environment and PPO, first on the MLP (KL anchor, critic warm-up, production
  shaping) and then on the GNN and CNN, including the V3 recipe and the table sweep.
- **Deepro Pasha:** the imitation pipeline (data reader, network, training configurations and trainer),
  the MLP policy/value network, the five loss weightings and the milestone MLP imitation models.
- **Erick Rodriguez:** the evaluation harness, the first one-move lookahead player, the analysis of
  where imitation disagrees with `F`, and the board CNN.

## Citation

```bibtex
@misc{catangrip2026,
  title  = {{CatanGRIP}: Catan Graph Network, Reinforcement Learning, Imitation-Based Problem Solving},
  author = {Kizior, Erik and Nguyen, Ben and Pasha, Deepro and Rodriguez, Erick},
  year   = {2026},
  note   = {Stanford CS230 project}
}
```

GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff).

## License and acknowledgements

CatanGRIP's code is released under the [MIT License](LICENSE). It builds on
[Catanatron](https://github.com/bcollazo/catanatron) by Bryan Collazo, which is licensed under GPL-3.0
and included here as a git submodule (not modified). Built for Stanford's CS230: Deep Learning. We used
Claude Code while developing the code; the team chose what to build, ran the experiments and checked
the results.
