"""Tests for scripts/evaluate/pick_best.py: the fixed rule that chooses round 2's final agent."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "evaluate"))

from pick_best import checkpoint_of, load, pick  # noqa: E402

FIELDS = "candidate,opponent,games,wins,win_rate\n"


def _csv(tmp_path, name, rows):
    path = tmp_path / name
    path.write_text(FIELDS + "".join(f"{c},{o},800,{round(r * 800)},{r}\n" for c, o, r in rows))
    return path


def test_highest_win_rate_against_the_deciding_opponent_wins(tmp_path):
    ab = _csv(tmp_path, "ab.csv", [("LA:/m/A.pt:0.25", "AB", 0.27), ("LA:/m/V1.pt:0.25", "AB", 0.30),
                                   ("LA:/m/V2.pt:0.25", "AB", 0.29)])
    f = _csv(tmp_path, "f.csv", [("LA:/m/A.pt:0.25", "F", 0.40), ("LA:/m/V1.pt:0.25", "F", 0.35)])
    rows, order = load([ab, f])
    assert pick(rows, order, "AB", "F") == "LA:/m/V1.pt:0.25"  # F doesn't override a better AB rate
    assert checkpoint_of(pick(rows, order, "AB", "F")) == "/m/V1.pt"
    assert pick(rows, order, "F") == "LA:/m/A.pt:0.25"
    assert pick(rows, order, "AB", "F", only=["LA:/m/A.pt:0.25", "LA:/m/V2.pt:0.25"]) == "LA:/m/V2.pt:0.25"


def test_ties_go_to_the_tiebreak_then_to_the_first_candidate(tmp_path):
    ab = _csv(tmp_path, "ab.csv", [("X", "AB", 0.3), ("Y", "AB", 0.3), ("Z", "AB", 0.3)])
    f = _csv(tmp_path, "f.csv", [("X", "F", 0.3), ("Y", "F", 0.4), ("Z", "F", 0.4)])
    rows, order = load([ab, f])
    assert pick(rows, order, "AB", "F") == "Y"


def test_candidates_without_results_against_the_deciding_opponent_are_skipped(tmp_path):
    rows, order = load([_csv(tmp_path, "f.csv", [("X", "F", 0.9)]),
                        _csv(tmp_path, "ab.csv", [("Y", "AB", 0.1)])])
    assert pick(rows, order, "AB", "F") == "Y"
