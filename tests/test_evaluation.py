"""Tests for catangrip/evaluation/harness.py. Run with: python -m pytest tests/test_evaluation.py"""

from catangrip.evaluation.harness import (
    evaluate,
    finishing_place,
    game_seed,
    is_valid_record,
    make_tasks,
    opponent_specs,
    matrix_table,
    play_game,
    play_many,
    play_task,
    wilson_interval,
)


def test_wilson_interval_known_values():
    low, high = wilson_interval(5, 10)
    assert abs(low - 0.2366) < 1e-3 and abs(high - 0.7634) < 1e-3
    assert wilson_interval(0, 10)[0] == 0.0  # never below 0
    assert wilson_interval(10, 10)[1] == 1.0  # never above 1


def test_wilson_interval_narrows_with_more_games():
    low_small, high_small = wilson_interval(25, 100)
    low_big, high_big = wilson_interval(250, 1000)
    assert high_big - low_big < high_small - low_small


def test_finishing_place():
    vps = [10, 7, 7, 4]  # seat 0 won
    assert finishing_place(vps, 0, winner_seat=0) == 1
    assert finishing_place(vps, 1, winner_seat=0) == 2  # tied with seat 2: both 2nd
    assert finishing_place(vps, 2, winner_seat=0) == 2
    assert finishing_place(vps, 3, winner_seat=0) == 4
    assert finishing_place([6, 8, 5, 8], 0, winner_seat=None) == 3  # truncated game


def test_play_game_record():
    record = play_game("R", "R", seed=1)
    assert record["status"] in ("finished", "truncated")
    assert 0 <= record["candidate_seat"] <= 3
    assert 1 <= record["place"] <= 4
    assert len(record["final_vps"]) == 4
    assert record["won"] == (record["status"] == "finished" and record["place"] == 1)


def test_evaluate_summary():
    games, summary = evaluate("W", "R", num_games=3, seed=0)
    assert len(games) == summary["games"] == 3
    assert summary["ci_low"] <= summary["win_rate"] <= summary["ci_high"]
    assert sum(summary["seat_counts"]) == 3
    assert [g["index"] for g in games] == [0, 1, 2]


def test_make_tasks():
    tasks = make_tasks(["R", "W"], ["R", "F", "AB"], num_games=5, seed=7)
    assert len(tasks) == 2 * 3 * 5
    assert len({t["seed"] for t in tasks}) == len(tasks)  # every game gets its own seed
    t = tasks[0]
    assert t["seed"] == game_seed(7, t["candidate"], t["opponent"], t["index"])


def test_is_valid_record():
    record = play_task(make_tasks(["R"], ["R"], num_games=1, seed=7)[0])
    assert is_valid_record(record, base_seed=7)
    assert not is_valid_record(record, base_seed=8)  # saved by a run with another seed
    assert not is_valid_record({k: v for k, v in record.items() if k != "index"}, 7)


def test_play_many_in_parallel():
    tasks = make_tasks(["R"], ["R"], num_games=4, seed=0)
    records = list(play_many(tasks, workers=2))
    assert sorted(r["index"] for r in records) == [0, 1, 2, 3]
    by_index = {t["index"]: t["seed"] for t in tasks}
    assert all(r["seed"] == by_index[r["index"]] for r in records)


def test_matrix_table():
    summaries = [{"candidate": "F", "opponent": "R", "win_rate": 0.5, "ci_low": 0.4, "ci_high": 0.6}]
    table = matrix_table(summaries, ["F"], ["R", "AB"])
    assert "| candidate | vs 3x R | vs 3x AB |" in table
    assert "| F | 50% (40%-60%) | n/a |" in table


def test_mixed_tables():
    assert opponent_specs("F") == ["F", "F", "F"]
    assert opponent_specs("F+AB+W") == ["F", "AB", "W"]
    assert opponent_specs("IL:runs/x/best.pt:0.5+F+R") == ["IL:runs/x/best.pt:0.5", "F", "R"]
    for bad in ("F+AB", "F++W", "F+F+F+F"):
        try:
            opponent_specs(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    record = play_game("W", "R+W+R", seed=3)
    assert record["opponent"] == "R+W+R" and record["status"] in ("finished", "truncated")


def test_single_bot_tables_are_unchanged():
    # The mixed-table change must not move old results: same seed, same game as before.
    a = play_game("W", "R", seed=5)
    b = play_game("W", "R+R+R", seed=5)
    assert {k: v for k, v in a.items() if k not in ("opponent", "seconds")} ==            {k: v for k, v in b.items() if k not in ("opponent", "seconds")}
