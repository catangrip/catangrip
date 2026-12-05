# Imitation learning

This doc covers the imitation stage: networks trained to copy the built-in bots' moves, before any PPO or search. It has five sections: [the imitation trainer](#the-imitation-trainer) and its options; [the milestone MLP models](#milestone-mlp-models-and-five-loss-weightings), which compare five ways of weighting the imitation loss; [a comparison of MLP, CNN and GNN](#comparing-mlp-cnn-and-gnn) on the same 10,000 games; [the graph neural network](#the-graph-neural-network) that the later stages build on; and [the board CNN on 40,000 games](#the-board-cnn-on-40k-games), alone and inside one-move search.

## The imitation trainer

*Deepro Pasha.*

Run commands from the project root in PowerShell. Every new training entry point
has `deepro` in its filename. Reusable code lives in `catangrip/imitation/deepro_*.py`.

### Setup

PyTorch is one of the project's dependencies, so the standard install already includes
a CPU build:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

For an NVIDIA GPU (this was developed on an RTX 3070), a CUDA build can be installed with:

```powershell
.\.venv\Scripts\python.exe -m pip install "torch>=2.6" --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

See [official PyTorch installation guidance](https://pytorch.org/get-started/locally/)
for other machines. No torchvision, torchaudio, or separate CUDA toolkit is needed
by this training code. Device selection defaults to CUDA when PyTorch can use it;
`--device cpu` forces CPU. CPU threads default to two to limit contention with generation.

### Train an experiment

Baseline: expert behavior cloning and win-probability prediction.

```powershell
.\.venv\Scripts\python.exe scripts/train/train_imitation.py data/raw/milestone_4p_v1
```

Choose one policy strategy per experiment:

| `--policy-strategy` | Policy weighting |
| --- | --- |
| `bc` (default) | Uniform expert demonstrations |
| `teacher_balanced` | Inverse acting-bot frequency from expert training rows |
| `action_balanced` | Inverse square root of relative-action frequency in expert training rows |
| `outcome_weighted` | Weight 2 for a winning mover, 1 for a losing mover |
| `advantage_weighted` | Exponential of observed signed return minus frozen signed value, divided by beta |

All policy strategies use only games marked `policy`; losing expert moves remain.
Value training uses all finished games, including weak-bot games. Each policy loss
is a weighted mean over eligible rows, with weights capped by `--weight-cap 10`.
Teacher/action frequency weights are normalized against training frequencies before
capping. Outcome and advantage weights are normalized by their sum in the loss.
The advantage exponent has a numerical floor of -20 to avoid underflow at small
`--beta` values. These are practical ablations, not reproductions of every
referenced algorithm.

```powershell
.\.venv\Scripts\python.exe scripts/train/train_imitation.py data/raw/milestone_4p_v1 `
  --policy-strategy advantage_weighted --value-target win --auxiliary-weight 0.1
```

Advantage training first performs `--warmup-epochs 3` value-only epochs. It freezes
a copy of that model as the weighting baseline, then performs `--epochs 10`
joint epochs. Other strategies perform ten joint epochs without warm-up.

`--value-target win` uses binary cross-entropy on `(RETURN + 1) / 2`.
`--value-target return` uses MSE on signed `RETURN` with a tanh output.
Both expose a win-probability interpretation at inference. Optional points
prediction uses manifest final points divided by `vps_to_win`; points are an
auxiliary label, never an input. Loss = policy + primary value + auxiliary weight
times scaled-points MSE. The default auxiliary weight is zero.

Other options: `--epochs`, `--batch-size` (512), `--learning-rate` (0.0003),
`--hidden-size` (256), `--num-layers` (2 hidden layers), `--seed` (230), `--beta` (1), `--out`,
and `--skip-test`. Checkpoints saved before `--num-layers` existed load as 2-layer networks.
`--architecture gnn` trains the graph neural network (`catangrip/imitation/gnn.py`,
[below](#the-graph-neural-network)) instead of the MLP; `--hidden-size`
is then its node vector width and `--num-layers` its message-passing rounds. Its checkpoints load
and play through the same `IL:` player. Use `--help` for all flags.

### Data and reproducibility

The reader streams raw parquet game files and JSON logs, keeping one game plus
small minibatch buffers in memory. It never constructs the entire dataset table.
Raw probability features retain their original units (unlike the processed loader's
uint8 pip representation). Mean/std normalization is fitted on training games only.

The saved manifest snapshot pins games for the whole experiment. Incomplete
generation is rejected by default. To intentionally run a small development
experiment while generation continues:

```powershell
.\.venv\Scripts\python.exe scripts/train/train_imitation.py data/raw/milestone_4p_v1 `
  --allow-partial --max-games-per-split 3 --epochs 1 --skip-test
```

This is a partial-data experiment, not a full-dataset result. No background training
starts automatically. Truncated games are excluded; missing files, duplicate IDs,
inconsistent feature schemas, invalid labels, and missing expert train/validation
games fail clearly. Existing train/val/test game assignments are preserved.

Features are relative to the acting player. Raw robber-victim labels are absolute
colors, so the reader maps them to relative slots using JSON log seating.
Checkpoints record `deepro_actor_relative_v1` and the simulator action vocabulary.
This conversion does not change source data or the running generator.

The MLP has `--num-layers` ReLU hidden layers (two by default) and separate policy/value
heads, with an optional points head. Seeds control shuffling and initialization; bitwise equivalence across
different GPUs/PyTorch versions is not promised.

### Outputs and resume

Each experiment gets a new ignored `runs/deepro_...` directory with:

- Configuration, training statistics, and dataset snapshot.
- `metrics.jsonl`: epoch losses, expert policy CE/top-1/top-3, value Brier score,
  win log loss, calibration bins, and matchup breakdowns.
- `best.pt` and `last.pt`: model, normalization, feature order, action encoding,
  optimizer, RNG state, and frozen advantage baseline.
- `test_metrics.json` after final evaluation, unless `--skip-test` was selected.
- `status.json`: completion or failure information.

Best selection minimizes validation policy CE + primary value loss, without
demonstration weights or the auxiliary loss. Compare Brier and win log loss across
value-target variants; their selection scores have different scales.
Policy metrics are **unmasked** because source rows do not include legal masks.
They measure imitation, not tournament playing strength.

Resume after the last fully saved epoch:

```powershell
.\.venv\Scripts\python.exe scripts/train/train_imitation.py data/raw/milestone_4p_v1 `
  --resume runs/YOUR_RUN/last.pt --epochs 20 --skip-test
```

Resume reuses the original snapshot and hyperparameters. `--epochs` specifies the
total number of joint epochs, not additional epochs. Keep the original run directory
and best checkpoint. A run that has already evaluated the test split cannot resume;
use `--skip-test` for development runs to keep test evaluation reserved.

### Inference for future search code

```python
from catangrip.imitation.model import (
    load_checkpoint, predict, legal_mask_for_game, decode_action,
)
from catanatron.features import create_sample

model, checkpoint = load_checkpoint("runs/YOUR_RUN/best.pt")
sample = create_sample(game, color)
features = [sample[name.removeprefix("F_")] for name in checkpoint["feature_columns"]]
mask = legal_mask_for_game(game, color)
probabilities, win_probability = predict(model, features, mask)
action = decode_action(int(probabilities.argmax()), game, color)
```

The caller must supply observations from the acting player's permitted perspective.
The inference helper requires a nonempty legal mask and assigns zero probability
to illegal actions. It does not implement search or a tournament agent.

## Milestone MLP models and five loss weightings

*Deepro Pasha.*

Summarized on November 3, 2026 from the saved local training artifacts.

> **Not in this release:** the five milestone MLP checkpoints and their run folder
> (`runs/deepro_full_models_20261102_210210_519/`) are not included. Of the imitation
> models, only the GNN (`models/gnn_imitation/`) is published. The results below are
> kept as reported; commands that load these checkpoints need you to train your own.

**Behavior cloning (`bc`) is the best strategy under the configured validation
selection rule.** Its selected checkpoint achieves **80.80% test top-1 accuracy**
and **91.66% top-3 accuracy** when predicting expert actions. Teacher balancing
has the lowest test Brier score, with a small advantage over outcome weighting
and behavior cloning. These are offline prediction results; they do not establish
the agent's win rate in played games.

### Completed campaign

- Trainer: [`scripts/train/train_imitation.py`](../scripts/train/train_imitation.py).
- Artifacts: `runs/deepro_full_models_20261102_210210_519` (not included in the release).
- All five strategies completed successfully, each produced test metrics, and
  all five per-strategy stderr logs are empty.
- Campaign ran from November 2 at 21:02:10 to November 3 at 03:16:07, 2026
  (UTC-08:00), approximately 6 hours 14 minutes including preparation and evaluation.

### Data and shared settings

All five runs used byte-identical dataset snapshots of the complete
`milestone_4p_v1` dataset: **10,250 finished four-player games**, including
8,000 expert games eligible for both policy and value training and 2,250
additional games eligible for value training only. Splits were assigned by game.

| Split | Games | Expert games | Value rows | Policy rows |
| --- | ---: | ---: | ---: | ---: |
| Train | 8,192 | 6,413 | 2,670,639 | 2,067,386 |
| Validation | 1,027 | 787 | 332,253 | 253,125 |
| Test | 1,031 | 800 | 334,575 | 256,603 |

The model uses 1,002 normalized input features, two 256-unit ReLU hidden layers,
and separate policy and win-probability heads over a 370-action vocabulary.
Training used CUDA, PyTorch `2.14.1+cu126`, Adam with learning rate `0.0003`,
batch size 512, seed 230, and no auxiliary points loss. Each strategy trained for
10 joint epochs; advantage weighting also used 3 initial value-only epochs
with beta 1.0. Policy weights were capped at 10.

| Strategy | Policy weighting |
| --- | --- |
| `bc` | Uniform expert demonstrations |
| `teacher_balanced` | Inverse acting-bot frequency |
| `action_balanced` | Inverse square root of action frequency |
| `outcome_weighted` | Winning mover weighted 2, losing mover weighted 1 |
| `advantage_weighted` | Exponential advantage relative to a frozen value baseline |

### How the strategies work

Each strategy learns to predict the action recorded in an expert demonstration.
For a state `s` and demonstrated action `a`, the policy's error is
`CE = -log pi(a | s)`: assigning more probability to the demonstrated action
reduces the error. The strategies differ in how much each demonstration counts
in the minibatch loss:

```text
policy_loss = sum(weight_i * CE_i) / sum(weight_i)
total_loss = policy_loss + value_loss
```

The sums include only policy-eligible expert rows. Losing experts' moves remain
eligible in every strategy. The value head learns whether the acting player
eventually won, using ordinary, unweighted binary cross-entropy over all eligible
value rows. Policy weights are treated as fixed numbers during backpropagation
and capped at 10. Because the heads share hidden layers, changing policy weights
can also affect value predictions.

#### Behavior cloning (`bc`)

Every expert demonstration receives weight 1. The network learns the overall
distribution of expert actions, so frequently observed teachers and actions
contribute more training examples. This provides the baseline for assessing
whether the other weighting schemes improve learning.

#### Teacher balancing (`teacher_balanced`)

Demonstrations from less frequent bot types receive more weight. If bot type `b`
contributes `n_b` expert training rows, there are `K` observed bot types, and
`N` expert rows in total, its weight before capping is `N / (K * n_b)`.
Counts come only from the training split and refer to the bot taking the action,
rather than the game's matchup or an individual seat.

In this campaign, AlphaBetaPlayer contributed 740,174 expert training rows and
ValueFunctionPlayer contributed 1,327,212. Their weights are approximately 1.40
and 0.78, respectively. This gives each bot type equal total weight across the
training rows before capping and minibatch normalization, reducing the influence
of the more common teacher.

#### Action balancing (`action_balanced`)

Demonstrations of less frequent actions receive more weight. The initial weight
for action `a` is `1 / sqrt(max(n_a, 1))`, where `n_a` counts that action in expert
training rows. These weights are rescaled to have mean 1 over the expert training
rows before applying the cap. An action observed 100 times therefore receives
10 times the initial weight of one observed 10,000 times.

Counts use the specific action index in the actor-relative vocabulary, rather
than broad categories such as building or trading. Square-root weighting softens
the imbalance without fully equalizing action frequencies; it can also emphasize
rare or noisy demonstrations. Actions absent from training supply no positive
demonstrations even though the implementation gives them a finite table weight.

#### Outcome weighting (`outcome_weighted`)

Every expert action taken by the eventual winner receives weight 2; every expert
action taken by a losing player receives weight 1. For example, a winner's move
contributes twice the policy error of an equally mispredicted loser's move before
normalization. The outcome is measured from the acting player's perspective.

This favors behavior associated with winning games while retaining losing
examples. It assigns the same weight to all of a player's moves in a game,
so it cannot distinguish a decisive good move from a mistake made by the winner.

#### Advantage weighting (`advantage_weighted`)

First, the shared network trains for three value-only warm-up epochs. A frozen
copy of the resulting model then supplies a baseline win probability `p_base(s)`
throughout the ten joint epochs. For each expert demonstration, the trainer
converts that probability to a signed value and compares it with the observed
signed outcome:

```text
R = +1 if the acting player eventually won, otherwise -1
V_base(s) = 2 * p_base(s) - 1
A = R - V_base(s)
weight = exp(clip(A / beta, -20, log(10)))
```

Here `beta = 1`; smaller beta would make the weighting more aggressive. A win
from a state with baseline win probability 0.2 receives weight `exp(1.6)`, about
4.95, while a loss from that state receives `exp(-0.4)`, about 0.67. Thus the
method emphasizes unexpectedly good outcomes and downweights unexpectedly bad
ones relative to the baseline's prediction.

This is an outcome-based advantage estimate: it does not estimate the chosen
action's value separately or prove that a particular move caused the result.
The frozen baseline determines weights; the live value head continues learning
during joint training. The exponent floor prevents numerical underflow, and the
upper bound enforces the weight cap. With signed outcomes and beta 1, the
theoretical maximum weight is `exp(2)`, so this campaign's cap of 10 is inactive
for advantage weighting.

These are practical offline weighting experiments. Their implementation is in
[`policy_weights` and `objectives`](../catangrip/imitation/model.py), with
warm-up scheduling in [the trainer](../catangrip/imitation/train.py).

### Validation and checkpoint selection

Each run selected `best.pt` by minimizing **validation policy cross-entropy +
validation primary value loss (binary cross-entropy)** over joint epochs.
These evaluation losses do not use demonstration weights. Lower loss and Brier
scores are better; higher top-1/top-3 accuracy is better.

| Strategy | Selected epoch | Policy CE | Value BCE | Combined score | Top-1 | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`bc`** | 5 | 0.6634 | 0.4599 | **1.1233** | **80.36%** | 0.1414 |
| `teacher_balanced` | 5 | 0.6703 | 0.4591 | 1.1294 | 80.09% | 0.1412 |
| `outcome_weighted` | 5 | 0.6751 | 0.4570 | 1.1320 | 80.16% | **0.1410** |
| `action_balanced` | 6 | 0.7538 | 0.4541 | 1.2079 | 76.92% | 0.1431 |
| `advantage_weighted` | 6 (joint epoch 3) | 0.8580 | 0.5747 | 1.4327 | 76.38% | 0.1612 |

Epoch numbers include warm-up for advantage weighting. Test evaluation loaded
each run's selected checkpoint, rather than its final epoch.

### Held-out test results

| Strategy | Policy CE | Top-1 | Top-3 | Value Brier | Win log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`bc`** | **0.6504** | **80.80%** | **91.66%** | 0.1427 | 0.4641 |
| `teacher_balanced` | 0.6576 | 80.52% | 91.51% | **0.1415** | 0.4589 |
| `outcome_weighted` | 0.6619 | 80.57% | 91.42% | 0.1418 | 0.4577 |
| `action_balanced` | 0.7455 | 77.27% | 90.88% | 0.1464 | **0.4574** |
| `advantage_weighted` | 0.8467 | 76.61% | 87.33% | 0.1618 | 0.5657 |

Action balancing has the lowest test win log loss (0.4574); outcome weighting
is next at 0.4577. Brier and log loss can
rank models differently because log loss penalizes confident errors more heavily.

Policy metrics cover expert rows only and are **unmasked**: top-k predictions
range over the whole action vocabulary. Value metrics cover all eligible rows.
Brier is mean squared error between predicted win probability and the binary
outcome. Win log loss clips probabilities to avoid numerical infinities, so it
can differ from the primary BCE used in checkpoint selection.

#### Test imitation accuracy by expert matchup

| Expert matchup | Policy rows | BC top-1 | Teacher-balanced | Action-balanced | Outcome-weighted | Advantage-weighted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `expert_AB4` | 63,438 | 77.93% | **78.14%** | 75.05% | 77.91% | 74.06% |
| `expert_AB2-F2` | 58,288 | **80.06%** | 79.68% | 76.50% | 79.80% | 75.91% |
| `expert_F4` | 134,877 | **82.48%** | 82.00% | 78.64% | 82.16% | 78.10% |

`AB` denotes AlphaBetaPlayer and `F` denotes ValueFunctionPlayer. Mixed and weak
matchups contribute value labels but have no policy metrics. The aggregate
policy result weights rows equally; `expert_F4` contributes over half the test
policy rows.

### Interpretation and limitations

- BC leads on the configured combined validation objective and aggregate test
  imitation metrics. Relative to BC, action and advantage weighting reduce test
  top-1 accuracy by 3.54 and 4.20 percentage points, respectively.
- Teacher and outcome weighting remain close to BC. Teacher balancing reduces
  test Brier by about 0.0011, but this single-seed comparison provides no estimate
  of uncertainty or statistical significance.
- Later epochs trade better imitation for worse value prediction. For BC,
  validation policy CE improves from 0.6634 at selected epoch 5 to 0.6238 at
  epoch 10, while Brier worsens from 0.1414 to 0.1614. Advantage weighting's
  Brier worsens from 0.1612 at selected epoch 6 to 0.1889 at epoch 13.
  This is consistent with value overfitting and supports retaining selected
  checkpoints rather than the final weights.
- The results do not measure legal-action accuracy, tournament win rate, or
  gains from search. Correlated positions within games also mean row counts
  should not be treated as independent samples for confidence intervals.
- Use validation results for strategy selection. The reported test results
  should remain a held-out assessment rather than a hyperparameter tuning target.

BC's `best.pt` (`runs/deepro_full_models_20261102_210210_519/bc/best.pt`, not included in the release)
is the natural starting checkpoint for subsequent legal-mask inference and
gameplay evaluation under the current selection rule.

### Development runs outside the comparison

Two partial-data smoke runs each used only nine games and skipped test evaluation.
They confirm completion of the training paths, rather than competitive quality.

| Run | Configuration | Completed epochs | Final validation top-1 | Final validation Brier |
| --- | --- | ---: | ---: | ---: |
| `deepro_smoke_bc` | BC, win target, hidden size 64 | 1 joint | 1.51% | 0.2468 |
| `deepro_smoke_advantage` | Advantage weighting, signed-return target, hidden size 64, auxiliary weight 0.1 | 1 warm-up + 1 joint | 0.91% | 0.2394 |

### Using the training scripts and checkpoints

In the original project, the five selected `best.pt` checkpoints and each strategy's
configuration, statistics, dataset snapshot, epoch metrics, test metrics, and completion
status were kept under `runs/deepro_full_models_20261102_210210_519/`. That folder is
not included in this release.

#### Install and train

Use Python 3.12 or newer. From the project root in PowerShell, initialize the
simulator submodule and install the packages into a virtual environment:

```powershell
git submodule update --init --recursive
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e "./catanatron[gym]" -e ".[dev]"
```

To use an NVIDIA GPU, install a compatible CUDA build of PyTorch as described in
[the trainer's setup](#setup). The checkpoints also load on CPU.

Training requires the raw dataset. If it is not already available locally, generate it first:

```powershell
.\.venv\Scripts\python.exe scripts/data/generate_dataset.py configs/datasets/milestone_4p_v1.toml
```

Train one strategy with the full campaign's settings (the remaining settings
use the defaults documented above):

```powershell
.\.venv\Scripts\python.exe scripts/train/train_imitation.py data/raw/milestone_4p_v1 --policy-strategy bc --value-target win --epochs 10 --device auto
```

Replace `bc` with any strategy from this report. `--device auto` uses CUDA when
available and otherwise CPU; `--device cpu` forces CPU. Each invocation creates a
new run directory. Run `scripts/train/train_imitation.py --help` with the same
Python interpreter for all options, and use `--skip-test` for development runs
that should reserve held-out test evaluation.

#### Load a checkpoint and choose a legal action

Inference needs no raw training dataset: each checkpoint stores its model,
normalization statistics, feature order, and action vocabulary. This Python
example loads the selected BC model on CPU and chooses a legal action from a
new game. Substitute another strategy directory to use its selected model (the
milestone checkpoints aren't included in the release; point `path` at your own run).

```python
from catanatron import Color, Game, RandomPlayer
from catanatron.features import create_sample
from catangrip.imitation.model import (
    decode_action, legal_mask_for_game, load_checkpoint, predict,
)

path = "runs/deepro_full_models_20261102_210210_519/bc/best.pt"
model, checkpoint = load_checkpoint(path, device="cpu")
game = Game([RandomPlayer(color) for color in Color])
color = game.state.current_color()
sample = create_sample(game, color)
features = [
    sample[name.removeprefix("F_")]
    for name in checkpoint["feature_columns"]
]
mask = legal_mask_for_game(game, color)
probabilities, win_probability = predict(model, features, mask)
action = decode_action(int(probabilities.argmax()), game, color)
print(action, win_probability)
```

Supply observations for the player actually making the decision and always pass
the current legal-action mask. `predict` returns action probabilities and the
acting player's predicted win probability; this example chooses the highest
probability legal action without search.

Finished checkpoints are for inference and evaluation. The trainer rejects
resuming runs that have already evaluated the test split. To resume your own
development run, train with `--skip-test`, retain its `best.pt` and `last.pt`,
then pass `--resume runs/YOUR_RUN/last.pt --epochs 20 --skip-test` together with
the dataset path. The epoch count is the total desired joint epochs.

### Sources

All numbers come from saved local artifacts; no training was rerun for this
summary. The run artifacts below are not included in the release.

- Campaign status and timestamps: `runs/deepro_full_models_20261102_210210_519/campaign.json`.
- Shared configuration (`runs/deepro_full_models_20261102_210210_519/bc/config.json`),
  dataset snapshot (`runs/deepro_full_models_20261102_210210_519/bc/dataset_snapshot.json`),
  and training statistics (`runs/deepro_full_models_20261102_210210_519/bc/statistics.json`).
- Per-strategy `metrics.jsonl` files provide validation metrics, phases, and
  selection scores; `test_metrics.json` files provide held-out aggregate,
  calibration, and matchup metrics; `status.json` files confirm completion.
- [Training and evaluation implementation](../catangrip/imitation/train.py)
  and [training usage documentation](#the-imitation-trainer).

## Comparing MLP, CNN and GNN

*Erick Rodriguez.*

This experiment came after the GNN ([below](#the-graph-neural-network)), whose `--architecture` switch it uses. It trains Erik's GNN as one of its four models.

**Question.** Our imitation MLP loses to `F` mostly on deciding where to build ([`evaluation.md`](evaluation.md)). Two explanations are possible:
- **Missing information:** each spot's production, which `F`'s formula uses and encoder `v1` leaves out.
- **Missing structure:** one rule for "what makes a spot good" that every spot on the board shares.

**Answer.** Both help, and structure helps more on the moves that decide games.
- A CNN over Catanatron's board tensor wins **20.1% (18.2%-22.2%) of 1,600 games** against 3x `F`. That is up from 11.9% (10.4%-13.6%, also 1,600 games) for the MLP, on the same data with the same recipe.
- Erik's GNN, trained the same way, wins 20.8% (17.1%-25.0%, 400 games). The two spatial models are tied.
- Giving the MLP each node's production moves it to 16.3% (400 games), a significant gain (p = 0.02). The CNN's further 3.9 points isn't significant in win rate (p = 0.08). On building moves, though, the difference is large: 88% offline accuracy for the CNN against 58% for MLP + production, only 3 points above the plain MLP.

### Design: four models, one change at a time

| Model | Board information | Spatial structure | Parameters |
|---|---|---|---|
| MLP 2x256 (baseline, Deepro's architecture) | `v1`: tile resources and dice probabilities, buildings, roads | none: every spot has its own weights | 417,907 |
| MLP + production | `v1` plus each node's production per resource (54 x 5 = 270 inputs) | none | 487,027 |
| **CNN 64x4** (ours) | the board tensor, whose resource planes are each node's production | 3x3 filters shared across the 21 x 11 grid, location heads | 341,672 |
| GNN 128x4 (Erik's, [below](#the-graph-neural-network)) | per-node features, including production | message passing on the 54-node graph, location heads | 376,296 |

The models differ in one thing at a time:
- **MLP vs MLP + production** isolates the information.
- **MLP + production vs CNN or GNN** isolates the structure.

All four see the same information: nothing hidden, and the same 1,002 `v1` features underneath.

**The board tensor** ([`catangrip/encoding/board.py`](../catangrip/encoding/board.py)). This is Catanatron's 20 x 21 x 11 "board" observation, rebuilt from `v1` rows, so no dataset needed regenerating. The channels are:
- each player's buildings and roads;
- WOOD, BRICK, SHEEP, WHEAT and ORE, each holding every node's summed dice probability for that resource;
- the robber;
- the six port types.

It runs on numpy or on GPU tensors inside the training loop. Tests check that it equals Catanatron's `create_board_tensor` on real games, and that the cell layout is the same on every map.

**The CNN** ([`catangrip/imitation/cnn.py`](../catangrip/imitation/cnn.py)):
- **Input:** the 20 planes plus 2 fixed planes marking node and road cells. A 3x3 stem feeds 4 residual blocks (GroupNorm, ReLU, 3x3 conv) of width 64.
- **Non-board features:** the 76 numbers that aren't on the board (hands, VPs, bank, development cards, phase) go through a small MLP. The result is added to every cell.
- **Location heads, as in the GNN:**
  - the "settle here" and "city here" logits are read at each node's cell;
  - "road here" is read at the road's cell;
  - the robber logits come from the mean of the tile's 6 corners, with one output per victim choice.
- **Pooled outputs:** the other 95 actions and the value come from the pooled board plus the non-board features.
- **Compatibility:** the 370 logits come out in `ACTION_ENCODING` order, so the trainer, the `IL` player and the harness work unchanged.

### Setup

- **Data:** `il_f4_v1` ([`configs/datasets/il_f4_v1.toml`](../configs/datasets/il_f4_v1.toml)): 10,000 games of four `F` bots, split by game into 8,002 train (2.64M moves), 981 validation (324k) and 1,017 test (334k).
- **Recipe, the same for all four:**
  - training: `action_balanced` policy weighting, value target `win`, 10 epochs, Adam with learning rate 3e-4, batch 512, seed 230;
  - checkpoint: the epoch with the lowest validation policy cross-entropy plus value loss. That was epoch 10 for the CNN and the GNN, epoch 9 for MLP + production, and epoch 6 for the MLP.
- **Hardware:** the laptop's RTX 4060, with all four models training at once. Epochs took 19-36 minutes, limited by reading data, not by the GPU.
- **Scoring:**
  - **Win rate against 3x `F`:** [`scripts/evaluate/evaluate.py`](../scripts/evaluate/evaluate.py), seed 230, 400 games. The CNN went to 1,600 games, a choice made before its final model had played any. The MLP baseline went to 1,600 games afterwards, to match the CNN's precision in the milestone table.
  - **Offline accuracy by move type:** [`scripts/evaluate/accuracy_by_move_type.py`](../scripts/evaluate/accuracy_by_move_type.py), on 1,000 test games.
  - **Agreement with `F` in live games:** [`scripts/evaluate/agreement_with_f.py`](../scripts/evaluate/agreement_with_f.py), 100 games.

### Results

**Win rates against 3x `F`:**

| Model | Wins vs 3x `F` (95% CI) | Games | Test top-1 | Test Brier | Agrees with `F` (live) | Costly mistakes per game |
|---|---|---|---|---|---|---|
| MLP 2x256 | 11.9% (10.4%-13.6%) | 1,600 | 81.6% | 0.150 | 80% | 3.2 |
| MLP + production | 16.3% (13.0%-20.2%) | 400 | 82.6% | 0.153 | 81% | 3.1 |
| **CNN 64x4** | **20.1% (18.2%-22.2%)** | 1,600 | 95.0% | 0.137 | 95% | 1.0 |
| GNN 128x4 | 20.8% (17.1%-25.0%) | 400 | 95.7% | 0.134 | 96% | 0.8 |

For reference, from the same harness:

| Agent | Games | Wins vs 3x `F` |
|---|---|---|
| `F` itself | 400 | 26% (22%-31%) |
| Deepro's `action_balanced` MLP (trained on the mixed AlphaBeta/F dataset) | 1,600 | 14.0% (12.4%-15.8%) |
| PPO from that MLP | 1,600 | 17.7% (15.9%-19.6%) |

**How sure each comparison is.** These are two-proportion z-tests on unpaired games, the same test as the milestone report's PPO comparison; p is two-sided.

| Comparison | Gap | z | p |
|---|---|---|---|
| CNN vs MLP | +8.2 points | 6.31 | < 0.0001 |
| MLP + production vs MLP | +4.3 points | 2.31 | 0.02 |
| CNN vs MLP + production | +3.9 points | 1.75 | 0.08 |
| CNN vs GNN | -0.6 points | 0.28 | 0.78 (tied) |
| CNN vs PPO | +2.4 points | 1.76 | 0.08 |
| CNN vs 25% (`F`'s strength) | -4.9 points | | the whole interval is below 25% |

In win rate, the two steps from the MLP to the CNN are about the same size, but only the first is significant on its own, and MLP + production has only 400 games. The offline and live-agreement numbers below show what each step does: production as inputs adds about 3 points of accuracy on building moves, and spatial structure about 30.

**Offline accuracy by move type** (top-1 over all 370 moves, 1,000 test games):

| Move type | MLP | MLP + production | CNN | GNN |
|---|---|---|---|---|
| all | 81.6% | 82.6% | 95.0% | 95.7% |
| building, all kinds | 54.7% | 57.6% | 88.1% | 89.3% |
| settlement (including the opening) | 53.5% | 57.4% | 84.4% | 84.0% |
| city | 75.1% | 77.7% | 96.0% | 97.2% |
| road | 51.1% | 53.5% | 88.4% | 90.3% |
| robber | 59.3% | 57.8% | 72.1% | 71.7% |
| maritime trade | 62.5% | 64.3% | 95.8% | 97.4% |

**Agreement with `F` in live games against 3x `F`**, by the move `F` would make (100 games each):

| `F` would play | MLP | MLP + production | CNN | GNN |
|---|---|---|---|---|
| opening settlement | 46% | 34% | 70% | 73% |
| road | 40% | 47% | 91% | 94% |
| settlement | 77% | 79% | 98% | 97% |
| city | 76% | 81% | 98% | 100% |
| robber | 71% | 71% | 83% | 85% |
| all decisions | 80% | 81% | 95% | 96% |
| costly mistakes per game | 3.2 | 3.1 | 1.0 | 0.8 |
| share of costly mistakes made in the opening | 32% | 42% | 57% | 62% |

**Training curves** (validation, per epoch, in `runs/board_vs_gnn_il_f4_v1/<model>/metrics.jsonl`):
- **The CNN and GNN were still improving at epoch 10.** CNN validation policy cross-entropy went 0.156, 0.157, 0.147, 0.139 over epochs 7-10, and top-1 went from 94.4% to 94.9%. The GNN's went 0.132, 0.131, 0.125, 0.114.
- **Their value heads were flat**, with validation Brier between 0.133 and 0.141.
- **The two MLPs' value heads overfit after epoch 4.** Validation value loss rose from 0.448 to 0.515 for the MLP while training value loss kept falling. That is why checkpoint selection stopped at epoch 6 for the MLP and epoch 9 for MLP + production, while their policies were still improving slowly. The overfitting doesn't affect the win rates directly, because the `IL` player picks moves with the policy head. It would matter for search or for a PPO critic built on the MLP's value.

### What we learned

1. **The gap was in location decisions, and a spatial model closes most of it.**
   - Building accuracy goes from 55% to 88% offline, and road agreement in live games from 40% to 91%.
   - Costly mistakes fall from 3.2 to 1.0 per game.
   - The CNN's grid and the GNN's true hex graph do equally well, so the exact geometry matters less than sharing weights across spots.
2. **Production as plain inputs helps, but not mainly on building moves.** It adds 4.3 points of win rate (p = 0.02, 400 games) but only about 3 points of building accuracy. The MLP gets the numbers but still has to learn separately, for each of the 54 spots, how to use them, so where its gain comes from is unclear.
3. **Copying `F` more closely has stopped buying wins.**
   - The GNN copies `F` slightly better than the CNN (95.7% vs 95.0%) and wins the same.
   - The CNN's epoch-7 checkpoint (94.4% validation top-1) won 22.3% of 400 games, against 20.1% for epoch 10. That is within noise.
   - A perfect copy of `F` would win about 25%, so imitation alone can't clear the project's bar of a confidence interval above 25%.
4. **What's left is mostly the opening.** Opening settlements are 4% of decisions but 57% of the CNN's remaining costly mistakes; roads are another 25%.
5. **This reproduces Erik's GNN result.** He reported 18.8% (400 games) on `il_f4_v1`; our GNN on the same data wins 20.8% (17.1%-25.0%), consistent with it. His GNN trained on `il_f4_v2` (40,000 games) wins 24.3% (20.3%-28.7%, 400 games), close to `F`; 22.7% over 1,000 more games ([GNN results](#the-graph-neural-network)).

### Checks

| Check | Result |
|---|---|
| Games complete and unique | 1,600 records, 1,600 distinct seeds and indices 0-1,599, all finished, all against 3x `F`, none truncated |
| No overlap with training | 0 of the 1,600 game seeds are among the 10,000 dataset games |
| Model chosen without games | `best.pt` is epoch 10, the lowest validation loss. It was saved at 10:26, and the first game was played at 10:27 |
| No cherry-picking | The 1,600-game run was decided before the final model's first 400 results. We report the final model, not the epoch-7 checkpoint that scored higher |
| Stable across the run | First 400 games: 21.0%. Next 1,200: 19.8% |
| Not a seat effect | 23.2%, 18.2%, 21.5% and 18.0% from seats 0-3 (358-435 games each). Weighting the four seats equally gives 20.2% instead of 20.1% |
| Same scoring as every other agent | The harness change made for this experiment only adds an optional argument that `evaluate.py` doesn't use, and the CNN plays through the same `IL` player |
| No hidden information | The CNN's input is computed from `v1` features only, and `tests/test_board_tensor.py` checks it against Catanatron's own tensor |
| Tests | `tests/test_board_tensor.py`, `tests/test_cnn.py` and `tests/test_evaluation.py` all pass (23 tests) |
| The MLP baseline's 1,600 games | The same checks pass: 1,600 unique finished games, none among the dataset's games, and the checkpoint (epoch 6) chosen on validation loss. 12.5% in the first 400 games and 11.8% in the next 1,200; 12.1% with the seats weighted equally |

**Caveats:**
- **One training seed.** The confidence intervals cover luck in the games, not in training. Another seed could move a model by a point or two.
- **MLP + production and the GNN have 400 games each**, so their intervals are about twice as wide as the CNN's and the MLP's.
- **Games aren't paired across models.** The harness seeds each game from the candidate's name, so each model plays different boards. The intervals are valid, but differences between models are less precise than with paired games.
- **Test top-1 isn't comparable with models trained on other datasets.** Copying a mix of AlphaBeta and `F` is harder than copying `F` alone.

### Reproducing it

From the repo root, Python 3.13 with CUDA PyTorch. Training takes 3-6 hours per model on a laptop GPU when the four run at once.

```bash
python scripts/data/generate_dataset.py configs/datasets/il_f4_v1.toml --workers 8
python scripts/train/train_imitation.py data/raw/il_f4_v1 --architecture cnn --hidden-size 64 --num-layers 4 \
    --policy-strategy action_balanced --value-target win --epochs 10 --seed 230 --device cuda \
    --out runs/board_vs_gnn_il_f4_v1/cnn
python scripts/evaluate/evaluate.py --candidates IL:runs/board_vs_gnn_il_f4_v1/cnn/best.pt --opponents F \
    --games 1600 --workers 8 --out-dir runs/board_vs_gnn_il_f4_v1/cnn/eval
python scripts/evaluate/accuracy_by_move_type.py data/raw/il_f4_v1 --checkpoints runs/board_vs_gnn_il_f4_v1/cnn/best.pt \
    --max-games 1000 --json runs/board_vs_gnn_il_f4_v1/cnn/accuracy_by_type.json
python scripts/evaluate/agreement_with_f.py --candidates IL:runs/board_vs_gnn_il_f4_v1/cnn/best.pt --games 100 --workers 8 \
    --out-dir runs/board_vs_gnn_il_f4_v1/cnn/agreement
```

The other models change only the trainer's flags and the output folder:

| Model | Flags | Output folder |
|---|---|---|
| MLP | `--architecture mlp --hidden-size 256 --num-layers 2` | `runs/board_vs_gnn_il_f4_v1/mlp` |
| MLP + production | `--architecture mlp_production --hidden-size 256 --num-layers 2` | `runs/board_vs_gnn_il_f4_v1/mlp_production` |
| GNN | `--architecture gnn --hidden-size 128 --num-layers 4` | `runs/board_vs_gnn_il_f4_v1/gnn` |

**Replaying the exact games.** The harness derives each game's seed from the candidate spec, so keep the path `runs/board_vs_gnn_il_f4_v1/cnn/best.pt` to replay the same 1,600 games. The CNN's checkpoint is not included in this release.

### Next

- **More data (stage 2): done.** Retrained on `il_f4_v2` (40,000 `F` games), the CNN wins 22.8% alone (400 games). Inside one-move search it wins 27.2% (25.1%-29.4%, 1,600 games). See [the board CNN on 40k games](#the-board-cnn-on-40k-games).
- **Above 25% needs more than imitation.** Options:
  - PPO from the CNN or GNN policy. `catangrip/rl/ppo.py` currently copies only MLP layers.
  - Search with a value trained to rank moves.
- **The opening is the biggest remaining target.**

## The graph neural network

*Erik Kizior.*

The code, the `il_f4_v2` checkpoint (`models/gnn_imitation/`) and the results are below. Erick's board CNN ([above](#comparing-mlp-cnn-and-gnn)) is a companion experiment that reproduces the `il_f4_v1` GNN result.

**Answer.** Yes. Trained the same way as the MLP, the GNN wins **24% (20%-29%) against 3x `F`** on `il_f4_v2`, against 14% for the 3x512 MLP on the same data, and is close to `F`: over 1,000 more games it wins 22.7% (20.2%-25.4%), about 2 points below `F`'s 25%. Most of the gain is in building and road placement.

**Question.** Does a model that sees the Catan board as a graph play better than our MLP, when both imitate `F` on the same data?

### Why

- **Our imitation models have plateaued at 14% against 3x `F`.** A 3x512 MLP trained on 40,000 more `F` games copied `F` more closely (86.7% validation top-1) but won no more than Deepro's 2x256 `action_balanced` (both 14%, 400 games; [`reinforcement_learning.md`](reinforcement_learning.md)). More capacity alone doesn't help.
- **The losses look like placement mistakes.** Erick's F-agreement analysis puts the gap to `F` in building and settlement placement. Ben's largest PPO gain came from a reward for production, which is decided by placement ([`reinforcement_learning.md`](reinforcement_learning.md)).
- **The MLP has to learn the board's geometry from scratch.** Our 1,002 features already describe the whole board (every node's buildings, every edge's roads, each tile's resource, dice probability and robber, the ports), but as a flat list. The network must learn, separately for every location, which nodes are adjacent and which tiles a node touches.

### What a GNN adds

The board is a fixed graph: 54 intersections (nodes), 72 road spots (edges), and 19 tiles, each touching up to 6 intersections. A GNN does **message passing**: each intersection starts with a vector describing itself (buildings by player, the resources and dice probabilities of its tiles, port, robber), then repeatedly updates it from its neighbors' vectors with a small network whose **weights are shared by all intersections**. After k rounds, each intersection's vector summarizes its k-step neighborhood: "unclaimed, touching 6-wheat and 8-ore, an opponent's road two steps away."

Two benefits over the MLP:

1. **Locality and weight sharing.** One rule for "what makes a spot good," learned from every spot at once, as a CNN filter is shared across an image. It follows the real hex adjacency, which a CNN on Catanatron's 21 x 11 board grid only approximates.
2. **Per-location outputs.** 275 of our 370 actions are tied to a board location: 54 settlement, 54 city, 72 road and 95 robber actions (19 tiles x 5 victim choices). A GNN can score them directly from the node, edge and tile vectors, instead of from one flat vector. This targets the placement weakness directly.

### Literature

- **GNN foundations:** Scarselli et al., "The Graph Neural Network Model" (2009); Kipf & Welling, GCN (ICLR 2017); Gilmer et al., message passing (ICML 2017); Veličković et al., graph attention (ICLR 2018); Battaglia et al., "Relational inductive biases, deep learning, and graph networks" (2018).
- **Board games:** Ben-Assayag & El-Yaniv, ["Train on Small, Play the Large"](https://arxiv.org/abs/2107.08387) (2021), replace AlphaZero's CNN with a GNN; trained for 3 days on small Othello boards, it beat AlphaZero trained for 30 days on the large board.
- **Catan:** Gendre & Kaneko, ["Playing Catan with Cross-dimensional Neural Network"](https://arxiv.org/abs/2008.07079) (ICONIP 2020): an architecture that mixes hex-board and per-player inputs with location-based outputs; first RL agent reported to beat JSettlers' heuristic agent. "Multi-Agent Board Game Strategy Through Simulation" (I/ITSEC, Dec 2025) uses a GNN state-to-action network for Catan (abstract only seen). Otherwise GNNs are barely explored for Catan, and not at all, as far as we found, for imitating a strong bot followed by PPO.

### Plan

**0. Confirm placement is the gap (no code).** Run `scripts/evaluate/accuracy_by_move_type.py` on `il_f4_v2`'s test games for the 3x512 model and Deepro's `action_balanced`. If building and placement accuracy are well below the overall ~87%, the GNN is aimed at the right problem.

**1. Graph inputs from existing data.** No new dataset: the graph is built from the `F_*` columns as data loads, using Catanatron's static board topology (`catanatron.models.board.STATIC_GRAPH` and the map's node, edge and tile ids). Node features: buildings per player (relative to the mover), production per resource from adjacent tiles, port type, adjacent robber. Edge features: road owner. The non-board features (hands, VPs, bank, dev cards, phase flags) stay a flat vector.

**2. Model.** A few rounds of message passing over the 54-node graph (plain PyTorch with a fixed adjacency matrix; no new dependency), plus an MLP over the flat features. Heads:

| Actions | Scored from |
|---|---|
| settlement, city (54 each) | node vectors |
| road (72) | the edge's two node vectors |
| robber (95) | tile vectors (pooled from the tile's nodes) with the victim choice |
| the other 95 (trades, dev cards, roll, end turn, discard) | pooled graph vector + flat features |
| value (win probability) | pooled graph vector + flat features |

The 370 logits come out in the existing `ACTION_ENCODING` order, so the trainer's losses and legal masks, and the `IL:` player and the harness, work unchanged.

**3. Fair comparison.** Same data (`il_f4_v1`, 10,000 `F` games, first; `il_f4_v2` if it helps), same `action_balanced` weighting, epochs and checkpoint selection as the MLP baseline. Report:

- win rate against 3x `F`, 400 games (the deciding number; 1,600 for any final claim);
- accuracy by move type, against the MLP on the same test games;
- parameters and training time.

**4. Then, if it helps:** use it as the starting point for Ben's PPO fine-tuning (`catangrip/rl/`), which currently assumes the MLP's shape.

### Risks

- **Imitation tops out at `F`'s strength (~25%).** The win here is a better starting point for PPO, not the final agent.
- **Wiring Catanatron's ids to our features** is where bugs will hide. A test should check that node features rebuilt from `F_*` match the live game state.
- **Robber and victim actions** don't map cleanly onto one location; they may need their own head.
- **Speed.** Message passing is slower per move than the MLP. Fine for training; check it doesn't slow evaluation games much.

### Running it

Code: `catangrip/imitation/gnn.py` (the network), `--architecture gnn` in the
imitation trainer, tests in `tests/test_gnn.py`. Two models were compared (MLP 2x256 and GNN 128x4, same data, strategy, epochs and seed), each
trained, then played for 400 games against 3x `F`, and measured for accuracy by move type.

**Baseline (decided 2026-11-09):** rather than training a new MLP, the GNN trains on `il_f4_v2`, where the 3x512 MLP was already trained with the same recipe (`action_balanced`, 10 epochs, seed 230, same splits). Both are scored in the same seeded games and on the same test moves.

**As built:**

- Node inputs (24 per intersection): buildings by player (8), production per resource from adjacent tiles (5), production blocked by the robber, robber adjacent, port type (6), roads touching it by player (4), number of land tiles touched. Edges: road owner by player.
- Message passing as dense products with the fixed 54 x 54 adjacency, residual updates with layer norm. With width 128 and 4 rounds the GNN has 376k parameters, slightly fewer than the 2x256 MLP's 418k.
- **Cost:** about 50x the MLP's arithmetic per move. On a laptop (M1 Pro, 4 threads): 2,500 moves/s for training, against 140,000 for the MLP, whose real limit is reading data (~7,000-9,000 moves/s). Expect 20-40 min per `il_f4_v1` epoch on CPUs; on a GPU it should be limited by reading data, like the MLP.
- PPO can't start from a GNN checkpoint yet: `catangrip/rl/ppo.py` copies MLP layers.

### Results

**Win rates against 3x `F`** (400 games each, seed 230, Wilson 95% CIs). Recipe for every model: `action_balanced`, value target `win`, 10 epochs, Adam 3e-4, batch 512, seed 230; checkpoint with the lowest validation loss.

| Model | Data | Parameters | Test top-1 | Wins vs 3x `F` | Notes |
|---|---|---|---|---|---|
| MLP 2x256 | `il_f4_v1` (10k games) | 418k | 81.7% | 13.5% (10.5%-17.2%) | |
| GNN 128x4 | `il_f4_v1` | 376k | 95.7% | 18.8% (15.2%-22.9%) | 8 CPUs, ~35 min/epoch |
| MLP 3x512 | `il_f4_v2` (40k games) | ~1.2M | 86.2% | 14% (11%-17%) | [`reinforcement_learning.md`](reinforcement_learning.md) |
| **GNN 128x4** | `il_f4_v2` | 376k | **96.75%** | **24.3% (20.3%-28.7%)** | one L4 GPU |
| `F` (reference) | | | | 26.0% (21.9%-30.5%) | same run as the GNN above |

- **GNN vs MLP**, two-proportion z-tests (games aren't paired): on `il_f4_v1`, 75 vs 54 wins, p = 0.04; on `il_f4_v2`, 97 vs ~56 wins, p < 0.001. The `il_f4_v2` GNN vs `F`: 97 vs 104, p = 0.57, tied.
- **More data helped the GNN, not the MLP.** Four times the data took the GNN from 18.8% to 24.3% (p = 0.06). The MLP stayed at 14% with four times the data and three times the parameters.
- **The `il_f4_v2` GNN's training:** validation policy CE by epoch 0.171, 0.118, 0.103, 0.099, 0.093, 0.085, 0.090, 0.087, 0.087, 0.076, still falling at epoch 10 (the best epoch). Test (3,939 games, the same test games as the 3x512 MLP): policy CE 0.0756 (MLP 0.387), top-3 99.65%, Brier 0.130 (MLP 0.143). Trained on one L4 GPU, epoch 1 and then epochs 2-10 with `--continue`; ~1,330 s per epoch (~9,400 moves/s).

**Accuracy by move type** (`il_f4_v1` test, 1,000 games, 329k moves, top-1):

| Move | Share of moves | MLP 2x256 | GNN 128x4 |
|---|---|---|---|
| all | 100% | 81.7% | 95.7% |
| build road | 10.4% | 50.9% | 90.2% |
| build settlement | 5.3% | 54.0% | 84.9% |
| build city | 2.2% | 75.6% | 97.3% |
| maritime trade | 7.5% | 62.2% | 97.7% |
| end turn | 25.1% | 81.5% | 97.1% |
| move robber | 4.6% | 59.5% | 71.4% |
| buy dev card | 0.7% | 73.5% | 96.2% |

Placement was the gap (step 0), and the GNN closes most of it: about 35 points on roads and 30 on settlements. The robber is still the weakest move type.

**Caveats.** One training seed per model; 400 games per model (about ±4 points); the `il_f4_v2` GNN's accuracy by move type isn't measured yet.

### Next

Imitation can at best tie `F` (about 25%), and the `il_f4_v2` GNN is already there, so clearing the project's bar (a CI entirely above 25%) needs something on top of it:

1. **Done: 1,000 more games** of the `il_f4_v2` GNN: 22.7% (20.2%-25.4%).
2. **Done: search with the GNN** ([`search.md`](search.md)). One-move lookahead with the GNN's value plus a small policy prior wins 30.1% (27.9%-32.4%) of 1,600 games against 3x `F`, above 25%.
3. **PPO from the GNN** (Track 2, [`reinforcement_learning.md`](reinforcement_learning.md)). Ben's PPO added 3.7 points to the MLP; `catangrip/rl/ppo.py` copies MLP layers only and needs a GNN policy.
4. **DAgger-style data:** play the GNN, label the positions it reaches with `F`'s moves, retrain.

## The board CNN on 40k games

*Erick Rodriguez.* Runs: 2026-11-19. Training ran on a single L4 GPU; the games ran on a laptop.

**Questions.** Two follow-ups to [the CNN comparison](#comparing-mlp-cnn-and-gnn):
1. Does 4x the data (`il_f4_v2`, 40,000 `F` games) make the board CNN a better player?
2. Does Erik's one-move search, `LA:<checkpoint>:<prior>`, work for the CNN too? With the GNN it wins 30.1% ([`search.md`](search.md)).

**Answers.**
- **With search, the new CNN beats `F`.** It wins **27.2% (25.1%-29.4%) of 1,600 games against 3x `F`**, with the prior (0.25) chosen on separate games first.
  - The whole interval is above 25%, but only just: its low end is 25.06%.
  - Against 25%, one-sided p = 0.02.
- **4x the data helped only a little, and not significantly.**
  - Alone, the CNN wins 22.8% (400 games), against 20.1% for the `il_f4_v1` CNN (p = 0.24).
  - In the same search it wins 27.2%, against 26.3% for the `il_f4_v1` CNN (Ben, [`reinforcement_learning.md`](reinforcement_learning.md); p = 0.58).
  - Offline, it copies `F` better: test top-1 goes from 95.0% to 96.5%.
- **The GNN is still better in search,** 30.1% against 27.2% (p = 0.07). Offline the two are nearly level: test top-1 96.75% against 96.5%.

### Training

- **Data:** `il_f4_v2` ([`configs/datasets/il_f4_v2.toml`](../configs/datasets/il_f4_v2.toml)), 40,000 games of four `F` bots. The split is the same as for Erik's GNN ([`models/gnn_imitation/README.md`](../models/gnn_imitation/README.md)), so the test set is the same 3,939 games (1.30M moves).
- **Model and recipe:** both unchanged from [the CNN comparison](#comparing-mlp-cnn-and-gnn).
  - The model is the CNN 64x4, with 341,672 parameters.
  - The recipe is `action_balanced` policy weighting and value target `win`, for 10 epochs. It uses Adam with learning rate 3e-4, batch 512 and seed 230.
  - The trainer kept the epoch with the lowest validation score. That was epoch 10, the last one.
- **Hardware:** 1 L4 GPU, 16 vCPU. Each epoch took 31.6-31.9 minutes.
- **Two training runs:**
  - epoch 1, with `--skip-test`;
  - epochs 2-10 plus the test, with `--continue`. The resumed run reuses the first run's feature statistics.

**Validation per epoch** (`runs/aws/imi-erick-cnn64-v2-fd61e0/run/metrics.jsonl`):

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Policy CE | 0.233 | 0.143 | 0.116 | 0.118 | 0.107 | 0.100 | 0.101 | 0.092 | 0.088 | 0.086 |
| Top-1 | 91.7% | 94.7% | 95.6% | 95.5% | 95.8% | 96.1% | 96.1% | 96.3% | 96.5% | 96.5% |
| Brier | 0.143 | 0.139 | 0.139 | 0.138 | 0.138 | 0.138 | 0.137 | 0.135 | 0.136 | 0.135 |

The policy was still improving slowly at epoch 10, and the value head was nearly flat from epoch 2.

**Test** (`test_metrics.json`):

| Model | Data | Test moves | Top-1 | Top-3 | Policy CE | Brier |
|---|---|---|---|---|---|---|
| CNN 64x4 ([above](#comparing-mlp-cnn-and-gnn)) | `il_f4_v1` | 334k | 95.0% | 99.35% | 0.135 | 0.137 |
| **CNN 64x4** | `il_f4_v2` | 1.30M | **96.5%** | **99.58%** | **0.086** | **0.133** |
| GNN 128x4 (Erik) | `il_f4_v2` | 1.30M (the same games) | 96.75% | 99.65% | 0.076 | 0.130 |

The value is well calibrated. In every tenth of predicted win chance, the observed win rate is within 3 points of the predicted one.

### Search

`LA:<checkpoint>:<prior>` scores each legal move by `value(s') + prior * log pi(a | s)` and plays the best (`catangrip/search/lookahead.py`; see [`search.md`](search.md)). Here the CNN supplies both the value and the policy.

**1. Prior sweep** (seed 230, 400 games each, `runs/eval/cnn_v2_search_prior/`):

| Agent | Wins | Win rate (95% CI) | Avg place | GNN, same settings ([`search.md`](search.md)) |
|---|---|---|---|---|
| CNN alone (`IL`) | 91 | 22.8% (18.9%-27.1%) | 2.42 | 22.7% (1,000 games) |
| `LA`, prior 0.1 | 111 | 27.8% (23.6%-32.3%) | 2.38 | not tested |
| **`LA`, prior 0.25** | **114** | **28.5% (24.3%-33.1%)** | **2.33** | 34.0% |
| `LA`, prior 0.5 | 92 | 23.0% (19.1%-27.4%) | 2.38 | 32.0% |
| `LA`, prior 1 | 73 | 18.3% (14.8%-22.3%) | 2.53 | 28.8% |

- **Prior 0.25 was chosen before any confirmation game:** it had the highest win rate. It is also the GNN's prior.
- **The CNN falls off faster than the GNN as the prior grows.** At prior 1, the CNN with search wins less than the CNN alone, which never happened for the GNN. With 400 games per row this is suggestive, not established.

**2. Confirmation** (prior 0.25, new seed 231, 1,600 games, `runs/eval/cnn_v2_search_confirm/`):

| Agent | Wins | Win rate (95% CI) | Avg place | Avg VPs |
|---|---|---|---|---|
| **`LA:runs/aws/imi-erick-cnn64-v2-fd61e0/run/best.pt:0.25`** | **435** | **27.2% (25.1%-29.4%)** | 2.34 | 6.82 |

The sweep's 28.5% was optimistic, as expected from taking the best of four. The confirmation's 27.2% is the number to report.

**Comparisons** (two-proportion z-tests on unpaired games, two-sided p unless noted):

| Comparison | Gap | z | p |
|---|---|---|---|
| New CNN + search vs 25% | +2.2 points | 2.02 | 0.02 (one-sided) |
| New CNN + search vs GNN + search (Erik, 30.1%, 1,600 games, seed 231) | -2.9 points | 1.84 | 0.07 |
| New CNN + search vs `il_f4_v1` CNN + search (Ben, 26.3%, 1,600 games, seed 231) | +0.9 points | 0.56 | 0.58 |
| New CNN alone (400 games) vs `il_f4_v1` CNN alone (20.1%, 1,600 games) | +2.7 points | 1.19 | 0.24 |
| New CNN + search vs new CNN alone (400 games) | +4.4 points | 1.80 | 0.07 |

### Checks

| Check | Result |
|---|---|
| Games complete and unique | 1,600 records with 1,600 distinct seeds and indices; all finished, none truncated |
| Independent of the sweep | 0 of the 1,600 seeds are among the sweep's 2,000 games |
| No overlap with training | 0 of the 1,600 seeds are among `il_f4_v2`'s 40,000 games (its full manifest) |
| Prior chosen without these games | 0.25 was fixed from the seed-230 sweep before the seed-231 run started |
| Model chosen without games | `best.pt` is the trainer's choice: epoch 10, the lowest validation score |
| Stable across the run | 28.0% in the first 400 games by index; 26.9% in the other 1,200 |
| Not a seat effect | 30.9%, 25.2%, 28.5% and 24.0% from seats 0-3 (388-414 games each). Weighting the seats equally gives 27.1% |
| Interrupted and resumed | The run stopped after 892 games when the laptop session ended. The same command then played only the missing 708; the unique seeds and indices above show that no game was played twice |

**Caveats:**
- **One training seed.** The intervals cover luck in the games, not in training.
- **Close to the line.** Another 1,600 games could land just under 25%.
- **The CNN alone has only 400 games,** so the data comparison is imprecise.
- **Games aren't paired across models.** The harness seeds each game from the candidate's spec, so each model plays different boards.
- **Tested against `F` only.** Not yet tested against `AB` or at mixed tables.

### Where the files are

- **Training outputs:** `runs/aws/imi-erick-cnn64-v2-fd61e0/run/` (`config.json`, `metrics.jsonl`, `test_metrics.json` and `status.json`).
- **The checkpoint (`best.pt`, 21 MB, epoch 10) is not included in this release.**
- **Games:** `runs/eval/cnn_v2_search_prior/` and `runs/eval/cnn_v2_search_confirm/`.
- **Replaying the same games:** keep the checkpoint at `runs/aws/imi-erick-cnn64-v2-fd61e0/run/best.pt`, because the harness derives each game's seed from the candidate spec.

### Reproducing it

Train the CNN with the trainer flags from [the CNN comparison](#comparing-mlp-cnn-and-gnn), on `data/raw/il_f4_v2`. Then, from the repo root, in PowerShell with Python 3.13 (use a relative checkpoint path on Windows, because bot specs are split on `:`):

```powershell
$C = "runs/aws/imi-erick-cnn64-v2-fd61e0/run/best.pt"
python scripts/evaluate/evaluate.py --candidates "IL:$C" "LA:${C}:0.1" "LA:${C}:0.25" "LA:${C}:0.5" "LA:${C}:1" --opponents F --games 400 --seed 230 --workers 8 --out-dir runs/eval/cnn_v2_search_prior
python scripts/evaluate/evaluate.py --candidates "LA:${C}:0.25" --opponents F --games 1600 --seed 231 --workers 8 --out-dir runs/eval/cnn_v2_search_confirm
```

On the laptop, with 8 workers, the sweep took 14 minutes and the confirmation about 12.

### Next

- **PPO from this CNN,** with Ben's recipe (`scripts/train/train_ppo.py --init`; see [`reinforcement_learning.md`](reinforcement_learning.md)). On the `il_f4_v1` CNN, PPO added about 7 points, both alone and inside search.
- **More imitation of `F` is unlikely to pay.** 4x the data moved the win rate by 1-3 points, and a perfect copy of `F` wins about 25%. Imitating a stronger teacher, such as one of our search agents, would raise that ceiling.
- **Against `AB`:** the CNN with search hasn't been tested there yet.
