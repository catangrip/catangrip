"""Tests for catangrip/evaluation/agreement.py. Run with: pytest tests/test_agreement.py"""

from catangrip.evaluation.agreement import (
    agreement_table,
    gap_tier,
    make_tasks,
    play_recorded,
    summarize,
)


def test_gap_tiers():
    assert gap_tier(0.0) is None  # a tie counts as agreement
    assert gap_tier(0.1) is None  # float rounding at F's ~1e15 scale
    assert gap_tier(3e14) == "VP"
    assert gap_tier(2.8e6) == "production"  # one pip on one tile
    assert gap_tier(1e3) == "expansion"  # one buildable node
    assert gap_tier(12.5) == "minor"  # a step of hand synergy


def test_f_agrees_with_itself():
    """F's own moves are always F's best, except where randomness re-rolls F's scores."""
    record = play_recorded(make_tasks(["F"], num_games=1, seed=1)[0])
    decisions = record["decisions"]
    assert len(decisions) > 30
    assert all(d["agree"] for d in decisions if not d["stochastic"])
    assert all(d["f_best"] >= 1 and d["legal"] > 1 for d in decisions)


def test_weaker_bot_disagrees_and_summary_adds_up():
    record = play_recorded(make_tasks(["R"], num_games=1, seed=1)[0])
    rows = summarize(record["decisions"])
    overall = rows[-1]
    assert overall["group"] == "all" and overall["decisions"] == len(record["decisions"])
    assert overall["agree"] < 0.9  # random moves rarely match F
    assert sum(r["decisions"] for r in rows[:-1]) == overall["decisions"]
    table = agreement_table(rows)
    assert table.startswith("| F would play |") and "| all |" in table
