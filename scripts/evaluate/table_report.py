"""Report a candidate's results across many tables, against reference bots in the same seat.

    python scripts/evaluate/table_report.py runs/R3/strong/summary.csv runs/R3/weak/summary.csv \
        --refs AB F --out runs/R3/table_report.md

At a mixed table 25% is not the even mark (a weak bot lifts everyone else), so each table compares
the agent's win rate with what each reference bot wins from the same seat at that table, with a
two-proportion z-test. The agent is the first candidate in the files unless --agent says otherwise.
Pooled rows add up the games of a group of tables: all of them, by how many AB bots sit at the
table, and the weak tables (no F or AB).
"""

import argparse
import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from catangrip.evaluation.harness import opponent_specs, wilson_interval  # noqa: E402


def load(paths):
    """{(candidate, table): (wins, games)} from summary.csv files; candidates in first-seen order."""
    cells, order = {}, []
    for path in paths:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                cells[(row["candidate"], row["opponent"])] = (int(row["wins"]), int(row["games"]))
                if row["candidate"] not in order:
                    order.append(row["candidate"])
    return cells, order


def z_test(wins_a, games_a, wins_b, games_b):
    """Two-proportion z statistic for "a wins more often than b" (pooled standard error)."""
    if games_a == 0 or games_b == 0:
        return float("nan")
    p = (wins_a + wins_b) / (games_a + games_b)
    se = math.sqrt(p * (1 - p) * (1 / games_a + 1 / games_b))
    return float("nan") if se == 0 else (wins_a / games_a - wins_b / games_b) / se


def groups(tables):
    """Named groups of tables for the pooled rows, in display order."""
    out = {"all tables": list(tables)}
    strong = [t for t in tables if {"F", "AB"} & set(opponent_specs(t))]
    out["tables with F or AB"] = strong
    for k in range(4):
        out[f"{k} AB at the table"] = [t for t in strong if opponent_specs(t).count("AB") == k]
    out["weak tables (R, W, VP only)"] = [t for t in tables if t not in strong]
    return {name: ts for name, ts in out.items() if ts}


def pooled(cells, candidate, tables):
    wins = sum(cells.get((candidate, t), (0, 0))[0] for t in tables)
    games = sum(cells.get((candidate, t), (0, 0))[1] for t in tables)
    return wins, games


def rate(wins, games):
    if games == 0:
        return "n/a"
    lo, hi = wilson_interval(wins, games)
    return f"{wins / games:.1%} ({lo:.1%}-{hi:.1%})"


def edge(cells, agent, ref, tables):
    a, b = pooled(cells, agent, tables), pooled(cells, ref, tables)
    if a[1] == 0 or b[1] == 0:
        return "n/a", float("nan")
    diff = 100 * (a[0] / a[1] - b[0] / b[1])
    z = z_test(*a, *b)
    return f"{diff:+.1f} (z {z:.1f})", z


def report(cells, order, agent, refs):
    tables = sorted({t for c, t in cells if c == agent},
                    key=lambda t: (opponent_specs(t).count("AB"), opponent_specs(t).count("F"), t))
    others = [c for c in order if c != agent]
    head = ["table", "games", agent] + others + [f"edge vs {r}" for r in refs] + ["beats all refs"]
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]

    def row(label, ts):
        cells_out = [label, str(pooled(cells, agent, ts)[1]), rate(*pooled(cells, agent, ts))]
        cells_out += [rate(*pooled(cells, c, ts)) for c in others]
        zs = []
        for r in refs:
            text, z = edge(cells, agent, r, ts)
            cells_out.append(text)
            zs.append(z)
        cells_out.append("yes" if zs and all(z > 1.96 for z in zs) else "no")
        lines.append("| " + " | ".join(cells_out) + " |")

    for t in tables:
        row(t if "+" in t else f"3x {t}", [t])
    lines.append("| **pooled** |" + " |" * (len(head) - 1))
    for name, ts in groups(tables).items():
        row(f"**{name}** ({len(ts)})", ts)
    note = ("Edge: the agent's win rate minus the reference's, in points, with a two-proportion z-test. "
            "'beats all refs' means z > 1.96 against every reference.")
    return "\n".join(lines) + "\n\n" + note + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("summaries", nargs="+", help="summary.csv files from scripts/evaluate/evaluate.py")
    parser.add_argument("--agent", help="the candidate to report on (default: the first one)")
    parser.add_argument("--refs", nargs="+", default=["AB", "F"], help="reference candidates")
    parser.add_argument("--out", type=Path, help="also write the report to this file")
    args = parser.parse_args()

    cells, order = load(args.summaries)
    text = report(cells, order, args.agent or order[0], args.refs)
    print(text)
    if args.out:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
