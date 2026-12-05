"""Pick the best candidate from evaluate.py results, by a rule fixed before the games are played.

    python scripts/evaluate/pick_best.py runs/val_AB/summary.csv runs/val_F/summary.csv --by AB --tiebreak F
    python scripts/evaluate/pick_best.py ... --print checkpoint   # just the checkpoint path of the winner

Rule: the highest win rate against --by; equal win rates go to the higher win rate against
--tiebreak, then to the earlier candidate on the command line's files. Only candidates with
results against --by are considered. Every row is printed to stderr, so a job's log shows
why the winner was chosen; the winner alone goes to stdout, for shell scripts.
"""

import argparse
import csv
import sys


def load(paths):
    """{(candidate, opponent): row} from summary.csv files; candidates in first-seen order."""
    rows, order = {}, []
    for path in paths:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                rows[(row["candidate"], row["opponent"])] = row
                if row["candidate"] not in order:
                    order.append(row["candidate"])
    return rows, order


def pick(rows, order, by, tiebreak=None, only=None):
    def rate(candidate, opponent):
        row = rows.get((candidate, opponent))
        return float(row["win_rate"]) if row else float("-inf")

    pool = [c for c in order if (c, by) in rows and (only is None or c in only)]
    if not pool:
        raise ValueError(f"no candidate has results against {by!r}")
    # max() keeps the first of equal keys, so ties beyond the tiebreak go to the earlier candidate.
    return max(pool, key=lambda c: (rate(c, by), rate(c, tiebreak) if tiebreak else 0.0))


def checkpoint_of(candidate):
    """'LA:/x/policy.pt:0.25' -> '/x/policy.pt' (the second field of a bot spec)."""
    return candidate.split(":")[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("summaries", nargs="+", help="summary.csv files from scripts/evaluate/evaluate.py")
    parser.add_argument("--by", required=True, help="opponent whose win rate decides, e.g. AB")
    parser.add_argument("--tiebreak", help="opponent whose win rate breaks ties, e.g. F")
    parser.add_argument("--only", nargs="+", help="consider only these candidates")
    parser.add_argument("--print", choices=["candidate", "checkpoint"], default="candidate")
    args = parser.parse_args()

    rows, order = load(args.summaries)
    winner = pick(rows, order, args.by, args.tiebreak, args.only)
    for c in order:
        cells = [f"{o}: {float(r['win_rate']):.1%} ({r['wins']}/{r['games']})"
                 for (cc, o), r in rows.items() if cc == c]
        print(("* " if c == winner else "  ") + c + "  " + "  ".join(cells), file=sys.stderr)
    print(winner if args.print == "candidate" else checkpoint_of(winner))


if __name__ == "__main__":
    main()
