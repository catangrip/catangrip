"""Make the paper's figures from the recorded results (PDF sized for a 5.5 in text width, plus PNGs).

    python scripts/figures/report_figures.py                 # writes docs/figures/*.pdf and *.png

Inputs, all in results/ (see results/README.md):
- the final table, `results/final_table/summary.csv`, and the second V3 training seed,
  `results/v3_seed1/summary.csv`;
- the table sweep, `results/table_sweep/strong_tables.csv`;
- test games of checkpoints saved during PPO, `results/training_curve/summary.csv`, on the final
  table's protocol (seed 235, 1,600 games each). The imitation GNN and both seeds' final V3 are rows of
  the final table, so their points come from its games.

The results record each candidate by the name it was played under, including the checkpoint path
used at the time (e.g. /opt/ml/... on the training machine). Those names are lookup keys here, so
they appear below exactly as recorded; the published checkpoints are in models/.

Figures:
- `stages`: win rate of every stage vs 3x F and 3x AB, with Wilson 95% CIs.
- `tables`: the table sweep: the final agent's lead over AB playing the same seat, per table.
- `training`: test win rate vs 3x F of checkpoints saved during PPO, run A then V3 (two seeds).
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from catangrip.evaluation.harness import wilson_interval  # noqa: E402

RESULTS = REPO_ROOT / "results"
FINAL = RESULTS / "final_table/summary.csv"
SEED1 = RESULTS / "v3_seed1/summary.csv"
SWEEP = RESULTS / "table_sweep/strong_tables.csv"
# The checkpoint folders as recorded in results/training_curve/summary.csv (lookup keys, see above).
RUN_A = Path("runs/aws/run-bennis1-gnn-ppo-a-a900a1/A")
RUN_V3 = Path("runs/aws/run-bennis1-rl-r2-8370bb/R2/V3")
RUN_V3S1 = Path("runs/aws/run-erik-v3-seed1-10545e/V3s1")

# Colors: the same bot keeps the same color in every figure (F blue, AB orange).
F_COLOR, AB_COLOR = "#2a78d6", "#eb6834"
SEED0_COLOR, SEED1_COLOR = "#6250d6", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"

TEXT_WIDTH = 5.5  # inches, NeurIPS 2026 \textwidth

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


PREVIEW = None  # a directory for PNG previews, set by --png


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf")
    if PREVIEW:
        fig.savefig(PREVIEW / f"{name}.png", dpi=250)


def read_summary(path):
    """{(candidate, opponent): (wins, games)}."""
    with open(path, newline="") as f:
        return {(r["candidate"], r["opponent"]): (int(r["wins"]), int(r["games"])) for r in csv.DictReader(f)}


def rate_ci(wins, games):
    low, high = wilson_interval(wins, games)
    return wins / games, low, high


def even_line(ax, vertical):
    """The 25% mark: a 4-player agent as strong as its three opponents."""
    style = dict(color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=0)
    (ax.axvline if vertical else ax.axhline)(0.25, **style)


def percent_axis(axis):
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))


def stages(out):
    final, seed1 = read_summary(FINAL), read_summary(SEED1)
    gnn = "runs/gnn_il_f4_v2_128x4/best.pt"
    v3 = "/opt/ml/input/data/dataset/V3/policy.pt"
    s1 = "/opt/ml/checkpoints/V3s1/policy.pt"
    # (label, candidate in the final table, candidate in the seed-1 run or None); top to bottom.
    rows = [
        ("F", "F", None),
        ("AB", "AB", None),
        (None, None, None),
        ("Imitation (GNN)", f"IL:{gnn}", None),
        ("  + one-move search", f"LA:{gnn}:0.25", None),
        ("  + turn search", f"TS:{gnn}:0.25:8:3", None),
        (None, None, None),
        ("PPO (V3)", f"IL:{v3}", f"IL:{s1}"),
        ("  + one-move search", f"LA:{v3}:0.25", f"LA:{s1}:0.25"),
        ("  + turn search", f"TS:{v3}:0.25:8:3", f"TS:{s1}:0.25:8:3"),
    ]
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 2.7))
    y = 0
    ticks, labels = [], []
    for label, cand, cand1 in rows:
        if label is None:
            y -= 0.55  # a gap between groups
            continue
        for opp, color, dy in (("F", F_COLOR, 0.14), ("AB", AB_COLOR, -0.14)):
            p, lo, hi = rate_ci(*final[(cand, opp)])
            ax.plot([lo, hi], [y + dy] * 2, color=color, lw=1.4, solid_capstyle="round", zorder=2)
            ax.plot(p, y + dy, "o", ms=4.6, color=color, mec="white", mew=0.8, zorder=3)
            if cand1:
                p1, _, _ = rate_ci(*seed1[(cand1, opp)])
                ax.plot(p1, y + dy, "o", ms=4.2, mfc="white", mec=color, mew=1.0, zorder=3)
        ticks.append(y)
        labels.append(label)
        y -= 1
    for group, ypos in (("Built-in bots", 0.55), ("Ours: imitation", ticks[2] + 0.55),
                        ("Ours: imitation + PPO", ticks[5] + 0.55)):
        ax.text(-0.005, ypos, group, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=7.5, fontweight="bold", color=INK)
    ax.set_yticks(ticks, labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(y + 0.5, 0.9)
    ax.set_xlim(0.10, 0.52)
    percent_axis(ax.xaxis)
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    even_line(ax, vertical=True)
    ax.text(0.252, 0.75, "even (25%)", color=MUTED, fontsize=7, ha="left", va="center")
    ax.set_xlabel("Win rate (1,600 games per point, 95% CI)")
    handles = [
        plt.Line2D([], [], color=F_COLOR, marker="o", ms=4.6, mec="white", lw=1.4, label="vs 3x F"),
        plt.Line2D([], [], color=AB_COLOR, marker="o", ms=4.6, mec="white", lw=1.4, label="vs 3x AB"),
        plt.Line2D([], [], color=INK2, marker="o", ms=4.2, mfc="white", lw=0, label="second training seed"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False,
              handlelength=1.6, borderaxespad=0.1, columnspacing=1.4)
    save(fig, out, "stages")
    plt.close(fig)


def tables(out):
    """The final agent's lead over AB playing the same seat, at each of the 25 tables with an F or AB."""
    cells = read_summary(SWEEP)
    agent = "TS:/opt/ml/input/data/dataset/V3/policy.pt:0.25:8:3"

    def n_ab(table):  # the 3x tables are named "F" and "AB"
        return 3 if table == "AB" else table.split("+").count("AB")

    groups = {}
    for t in {opp for cand, opp in cells if cand == agent}:
        (wa, na), (wb, nb) = cells[(agent, t)], cells[("AB", t)]
        pa, pb = wa / na, wb / nb
        half = 1.96 * np.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)
        groups.setdefault(n_ab(t), []).append((pa - pb, half, wa, na, wb, nb))
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH / 2 - 0.05, 2.2))
    x = 0
    for k in sorted(groups):
        rows = sorted(groups[k])
        xs = np.arange(x, x + len(rows))
        leads = np.array([r[0] for r in rows]) * 100
        halves = np.array([r[1] for r in rows]) * 100
        ax.errorbar(xs, leads, yerr=halves, fmt="o", ms=3.6, color=AB_COLOR, mec="white", mew=0.6,
                    elinewidth=1.0, capsize=0, zorder=3)
        # The group's pooled lead: all its games added up.
        pooled = (sum(r[2] for r in rows) / sum(r[3] for r in rows)
                  - sum(r[4] for r in rows) / sum(r[5] for r in rows)) * 100
        ax.plot([xs[0] - 0.4, xs[-1] + 0.4], [pooled, pooled], color=INK, lw=1.0, zorder=4)
        ax.text(xs.mean(), -0.05, str(k), transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=8, color=INK2)
        x += len(rows) + 1.2
    ax.axhline(0, color=INK2, lw=0.8, zorder=2)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_xlim(-0.8, x - 0.4)
    ax.set_ylim(-3, 27)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"+{v:.0f}" if v else "0"))
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.set_ylabel("Win-rate lead over AB (points)")
    ax.set_title("Lead over AB at each table", loc="left", fontsize=9, color=INK)
    ax.text(0.5, -0.14, "AB bots at the table (one point per table)", transform=ax.transAxes,
            ha="center", va="top", fontsize=9, color=INK)
    save(fig, out, "tables")
    plt.close(fig)


CHECKPOINTS = RESULTS / "training_curve/summary.csv"


def training(out):
    """Test win rate (greedy, vs 3x F) of checkpoints saved during PPO: run A, then V3 from run A.

    Same protocol as the final table (seed 235, 1,600 games per point). The points that are rows of
    the final table (the imitation GNN, and both seeds' final V3) are read from its games, so the
    figure and the table show the same numbers; the other checkpoints come from CHECKPOINTS.
    """
    cells = read_summary(CHECKPOINTS)
    final, seed1 = read_summary(FINAL), read_summary(SEED1)
    cells[("IL:runs/gnn_il_f4_v2_128x4/best.pt", "F")] = final[("IL:runs/gnn_il_f4_v2_128x4/best.pt", "F")]
    a, v3, s1 = str(RUN_A), str(RUN_V3), str(RUN_V3S1)
    cells[(f"IL:{v3}/policy.pt", "F")] = final[("IL:/opt/ml/input/data/dataset/V3/policy.pt", "F")]
    cells[(f"IL:{s1}/policy.pt", "F")] = seed1[("IL:/opt/ml/checkpoints/V3s1/policy.pt", "F")]
    files = (("policy_500016.pt", 0.5), ("policy_1000032.pt", 1.0), ("policy_1500000.pt", 1.5), ("policy.pt", 2.0))
    gnn = [("IL:runs/gnn_il_f4_v2_128x4/best.pt", 0.0)]
    run_a = gnn + [(f"IL:{a}/{f}", m) for f, m in files]
    end_a = run_a[-1]
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH / 2 - 0.05, 2.2))
    series = ((run_a, INK2, None), ([end_a] + [(f"IL:{v3}/{f}", 2 + m) for f, m in files], SEED0_COLOR, "seed 0"),
              ([end_a] + [(f"IL:{s1}/{f}", 2 + m) for f, m in files], SEED1_COLOR, "seed 1"))
    ends = {}
    for points, color, name in series:
        xs = np.array([m for _, m in points])
        stats = np.array([rate_ci(*cells[(c, "F")]) for c, _ in points])
        assert all(cells[(c, "F")][1] == 1600 for c, _ in points), "every point should be 1,600 games"
        ax.fill_between(xs, stats[:, 1], stats[:, 2], color=color, alpha=0.13, lw=0, zorder=1)
        ax.plot(xs, stats[:, 0], color=color, lw=1.4, marker="o", ms=3.6, mec="white", mew=0.6, zorder=3)
        if name:
            ends[name] = (xs[-1], stats[-1, 0])
    # Label the two seeds at their last points, pushed apart if they would overlap.
    (n0, (x0, y0)), (n1, (x1, y1)) = ends.items()
    gap = max(0.0, 0.022 - abs(y0 - y1)) / 2
    up, down = (n0, n1) if y0 >= y1 else (n1, n0)
    for name, (xe, ye) in ends.items():
        ax.text(xe + 0.1, ye + (gap if name == up else -gap), name, color=INK, fontsize=8,
                ha="left", va="center")
    ax.axvline(2.0, color=GRID, lw=0.8, zorder=0)
    ax.text(0.08, 0.485, "run A\n$\\beta$ 0.03", color=INK2, fontsize=8, ha="left", va="top")
    ax.text(2.1, 0.485, "V3, from run A\n$\\beta$ 0.01", color=INK2, fontsize=8, ha="left", va="top")
    even_line(ax, vertical=False)
    ax.text(4.95, 0.245, "even (25%)", color=MUTED, fontsize=7.5, ha="right", va="top")
    ax.set_xlim(-0.15, 5.0)
    ax.set_ylim(0.15, 0.49)
    ax.set_yticks([0.20, 0.30, 0.40])
    ax.set_xticks([0, 1, 2, 3, 4])
    percent_axis(ax.yaxis)
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.set_xlabel("PPO steps (millions)")
    ax.set_ylabel("Win rate vs 3x F")
    ax.set_title("Test win rate during PPO", loc="left", fontsize=9, color=INK)
    save(fig, out, "training")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs/figures")
    parser.add_argument("--no-png", action="store_true", help="write only the PDFs")
    args = parser.parse_args()
    global PREVIEW
    PREVIEW = None if args.no_png else args.out
    args.out.mkdir(parents=True, exist_ok=True)
    stages(args.out)
    tables(args.out)
    training(args.out)
    print(f"wrote stages.pdf, tables.pdf, training.pdf to {args.out}")


if __name__ == "__main__":
    main()
