"""Play candidate bots against three copies of each opponent, many times, and score them.

    from catangrip.evaluation.harness import evaluate
    games, summary = evaluate("AB", "F", num_games=200, workers=8)
    print(summary["win_rate"], summary["ci_low"], summary["ci_high"])

Players are Catanatron bot codes ("R", "W", "F", "AB", "AB:depth=3", ...).

Every game uses a new random board. Catanatron shuffles the seat order at the start
of each game, so over many games the candidate sits in each seat about equally often;
`summary["seat_counts"]` shows how often it got each seat, so that can be checked.

In 4-player games an agent exactly as strong as its opponents wins 25% of the time,
so a candidate playing against copies of itself is a good sanity check.

For a whole table (several candidates x several opponents), use make_tasks() and
play_many() directly, as scripts/evaluate/evaluate.py does.
"""

import contextlib
import io
import math
import multiprocessing
import os
import random
import statistics
import time

import numpy as np
from catanatron import Color, Game
from catanatron.models.map import build_map
from catanatron.players import REGISTRY
from catanatron.state_functions import get_actual_victory_points

NUM_PLAYERS = 4
# Same rules as the datasets in configs/datasets/
GAME_SETTINGS = {"map_type": "BASE", "vps_to_win": 10, "discard_limit": 7}


def wilson_interval(wins, games, z=1.96):
    """95% confidence interval (low, high) for a win rate.

    This is the Wilson score interval. Unlike the textbook p ± 1.96·sqrt(p(1-p)/n),
    it stays between 0 and 1 and behaves well with few games or rates near 0 or 1.
    """
    if games == 0:
        return (0.0, 1.0)
    p = wins / games
    denominator = 1 + z**2 / games
    center = (p + z**2 / (2 * games)) / denominator
    half_width = z * math.sqrt(p * (1 - p) / games + z**2 / (4 * games**2)) / denominator
    return (max(0.0, center - half_width), min(1.0, center + half_width))


def finishing_place(vps, seat, winner_seat):
    """Place of the player in `seat`: 1 is first, 4 is last.

    The winner is first. Everyone else is ranked by final victory points, and
    tied players share the better place. In a game with no winner
    (winner_seat is None), everyone is ranked by victory points.
    """
    if seat == winner_seat:
        return 1
    ahead = sum(
        1 for s, v in enumerate(vps) if s != seat and (s == winner_seat or v > vps[seat])
    )
    return 1 + ahead


def game_seed(base_seed, candidate, opponent, index):
    """Seed for one evaluation game, so the same run can be repeated exactly."""
    return random.Random(f"eval:{base_seed}:{candidate}:{opponent}:{index}").randrange(2**63)


def opponent_specs(opponent):
    """"F" -> ["F", "F", "F"]; "F+AB+W" -> ["F", "AB", "W"] (a mixed table)."""
    if "+" not in opponent:
        return [opponent] * (NUM_PLAYERS - 1)
    specs = opponent.split("+")
    if len(specs) != NUM_PLAYERS - 1 or not all(specs):
        raise ValueError(f"a mixed table needs {NUM_PLAYERS - 1} bot codes joined by '+', got {opponent!r}")
    return specs


def play_game(candidate, opponent, seed):
    """Play one 4-player game: `candidate` against three `opponent` bots.

    `opponent` is one bot code for three copies ("F"), or three codes joined by "+" for a
    mixed table ("F+AB+W"). Catanatron shuffles the seats either way.
    """
    # Map generation and the bots use the global RNGs; Game(seed=...) covers
    # dice, dev cards and seat order. Same as scripts/data/generate_dataset.py.
    random.seed(seed)
    np.random.seed(seed % 2**32)

    specs = [candidate] + opponent_specs(opponent)
    players = REGISTRY.build_all(specs, tuple(Color)[:NUM_PLAYERS])
    candidate_color = players[0].color
    game = Game(
        players,
        seed=seed,
        discard_limit=GAME_SETTINGS["discard_limit"],
        vps_to_win=GAME_SETTINGS["vps_to_win"],
        catan_map=build_map(GAME_SETTINGS["map_type"]),
    )

    start = time.time()
    with contextlib.redirect_stdout(io.StringIO()):  # Catanatron prints per game
        game.play()
    seconds = time.time() - start

    seating = list(game.state.colors)  # turn order: seat 0 moves first
    seat = seating.index(candidate_color)
    winner = game.winning_color()
    winner_seat = seating.index(winner) if winner is not None else None
    vps = [get_actual_victory_points(game.state, c) for c in seating]
    return {
        "seed": seed,
        "candidate": candidate,
        "opponent": opponent,
        "candidate_seat": seat,
        "status": "finished" if winner is not None else "truncated",
        "won": winner == candidate_color,
        "place": finishing_place(vps, seat, winner_seat),
        "candidate_vps": vps[seat],
        "final_vps": vps,
        "num_turns": game.state.num_turns,
        "seconds": round(seconds, 3),
    }


def make_tasks(candidates, opponents, num_games, seed=230):
    """One task per game: each candidate plays `num_games` games against each opponent."""
    return [
        {"candidate": c, "opponent": o, "index": i, "seed": game_seed(seed, c, o, i)}
        for c in candidates
        for o in opponents
        for i in range(num_games)
    ]


def play_task(task):
    """Play one task from make_tasks(). A top-level function, so worker processes can run it."""
    record = play_game(task["candidate"], task["opponent"], task["seed"])
    record["index"] = task["index"]
    return record


def play_many(tasks, workers=None, play=play_task):
    """Play the tasks and yield each game's record as soon as that game finishes.

    workers=None plays one game at a time in this process (simple, good for tests).
    workers=N plays N games at once in separate processes; records then arrive in
    whatever order the games finish, so use record["index"] to tell them apart.
    `play` turns one task into a record; it must be a top-level function so worker
    processes can find it (catangrip/evaluation/agreement.py passes its own).
    """
    if workers is None:
        for task in tasks:
            yield play(task)
        return

    # Bots break ties between equally good moves by iteration order over sets,
    # which depends on Python's string hash seed. Fresh ("spawn") workers pick
    # up the fixed seed. Same as scripts/data/generate_dataset.py.
    os.environ["PYTHONHASHSEED"] = "0"
    context = multiprocessing.get_context("spawn")
    with context.Pool(workers) as pool:
        yield from pool.imap_unordered(play, tasks)


def is_valid_record(record, base_seed):
    """True if a saved record is game record["index"] of a run with this base seed.

    Used to resume a run: saved games from a different seed, or saved before
    records had an index, don't count.
    """
    index = record.get("index")
    if index is None:
        return False
    expected = game_seed(base_seed, record["candidate"], record["opponent"], index)
    return record["seed"] == expected


def summarize(games):
    """Turn a list of play_game() records (one candidate, one opponent) into one row of results."""
    n = len(games)
    wins = sum(g["won"] for g in games)
    ci_low, ci_high = wilson_interval(wins, n)
    return {
        "candidate": games[0]["candidate"],
        "opponent": games[0]["opponent"],
        "games": n,
        "wins": wins,
        "win_rate": wins / n,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "avg_place": statistics.mean(g["place"] for g in games),
        "avg_vps": statistics.mean(g["candidate_vps"] for g in games),
        "truncated": sum(g["status"] == "truncated" for g in games),
        "seat_counts": [sum(g["candidate_seat"] == s for g in games) for s in range(NUM_PLAYERS)],
        "sec_per_game": statistics.mean(g["seconds"] for g in games),
    }


def matrix_table(summaries, candidates, opponents):
    """Markdown table: one row per candidate, one column per opponent,
    each cell "win rate (95% CI)". Cells with no games show "n/a"."""
    by_cell = {(s["candidate"], s["opponent"]): s for s in summaries}
    lines = [
        "| candidate | " + " | ".join(f"vs {o}" if "+" in o else f"vs 3x {o}" for o in opponents) + " |",
        "|---" * (len(opponents) + 1) + "|",
    ]
    for c in candidates:
        cells = []
        for o in opponents:
            s = by_cell.get((c, o))
            if s is None:
                cells.append("n/a")
            else:
                cells.append(f"{s['win_rate']:.0%} ({s['ci_low']:.0%}-{s['ci_high']:.0%})")
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def evaluate(candidate, opponent, num_games, seed=230, on_game=None, workers=None):
    """Play `num_games` games of `candidate` against three `opponent` bots.

    Returns (games, summary): the per-game records (sorted by index) and the summarize() row.
    `on_game(n, record)` is called after each game, e.g. to print progress or save it.
    """
    tasks = make_tasks([candidate], [opponent], num_games, seed)
    games = []
    for n, record in enumerate(play_many(tasks, workers)):
        games.append(record)
        if on_game is not None:
            on_game(n, record)
    games.sort(key=lambda g: g["index"])
    return games, summarize(games)
