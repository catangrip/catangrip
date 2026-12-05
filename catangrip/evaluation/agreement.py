"""F-agreement: in live games against 3x F, how often does a candidate make the move F would make?

    python scripts/evaluate/agreement_with_f.py --candidates IL:runs/.../action_balanced/best.pt --games 100

At every candidate decision with more than one legal move, F's formula (Catanatron's
base_fn, the one ValueFunctionPlayer maximizes) scores the position after each legal move.
The candidate agrees with F when its move scores as high as F's best (ties count as
agreement, because F breaks ties by list order).

When it disagrees, the size of the gap says what the mistake costs in F's eyes. F's
weights differ by orders of magnitude, so the gap's size names the term that caused it:

    VP           >= 1e13   about 3e14 per victory point
    production   >= 1e5    1e8 x production; one pip on one tile is about 2.8e6
    expansion    >= 200    reachable production (1e4 x production) and buildable nodes (1e3 each)
    minor        smaller   hand synergy (up to 100), cards in hand, dev cards, knights

This measures imitation of F, not strength: a move F dislikes can still be good.
Dice rolls and robber steals are random, so F's score for those moves is one random draw
(as it is when F itself decides); `stochastic` marks decisions that had such a move.
"""

import contextlib
import io
import random
import statistics
from collections import defaultdict

import numpy as np
from catanatron import Color, Game
from catanatron.models.enums import ActionType
from catanatron.models.map import build_map
from catanatron.players import REGISTRY
from catanatron.players.value import DEFAULT_WEIGHTS, base_fn

from catangrip.evaluation.harness import GAME_SETTINGS, NUM_PLAYERS, game_seed, play_many

TIE_TOLERANCE = 0.5  # F's values reach ~1e15, where float64 steps are 0.125
TIERS = (("VP", 1e13), ("production", 1e5), ("expansion", 200.0), ("minor", TIE_TOLERANCE))
F_FN = base_fn(DEFAULT_WEIGHTS)


def gap_tier(gap):
    """Name of F's term that a value gap is the size of; None if the gap is a tie."""
    for name, threshold in TIERS:
        if gap >= threshold:
            return name
    return None


def move_group(action, game):
    """Action type, with the opening placement (initial settlements and roads) separate."""
    name = action.action_type.value
    if game.state.is_initial_build_phase and name in ("BUILD_SETTLEMENT", "BUILD_ROAD"):
        return "INITIAL_" + name.removeprefix("BUILD_")
    return name


def is_stochastic(action):
    return action.action_type == ActionType.ROLL or (
        action.action_type == ActionType.MOVE_ROBBER and action.value[1] is not None
    )


def f_values(game, color, actions):
    """F's score of the position after each action, from `color`'s view."""
    values = []
    for action in actions:
        copy = game.copy()
        copy.execute(action)
        values.append(F_FN(copy, color))
    return np.array(values)


def decision_record(game, color, actions, chosen):
    """Compare the candidate's move `chosen` with F's opinion of every legal move."""
    values = f_values(game, color, actions)
    best = values.max()
    f_choice = actions[int(np.argmax(values))]  # F takes the first of tied moves
    gap = float(best - values[actions.index(chosen)])
    return {
        "turn": game.state.num_turns,
        "group": move_group(f_choice, game),  # what F would do
        "candidate_group": move_group(chosen, game),
        "legal": len(actions),
        "f_best": int((values >= best - TIE_TOLERANCE).sum()),
        "agree": gap < TIE_TOLERANCE,
        "same_type": chosen.action_type == f_choice.action_type,
        "gap": gap,
        "tier": gap_tier(gap),
        "stochastic": any(is_stochastic(a) for a in actions),
    }


def play_recorded(task):
    """Play one game of task["candidate"] against 3x F and record every candidate decision.

    A top-level function so worker processes can run it. Seeds come from the same
    scheme as the harness, but the extra simulations here use up random numbers, so the
    games aren't the same as the harness's games for that seed.
    """
    seed = task["seed"]
    random.seed(seed)
    np.random.seed(seed % 2**32)
    specs = [task["candidate"]] + ["F"] * (NUM_PLAYERS - 1)
    players = REGISTRY.build_all(specs, tuple(Color)[:NUM_PLAYERS])
    candidate = players[0]
    decisions = []
    decide = candidate.decide

    def recorded(game, playable_actions):
        playable_actions = list(playable_actions)
        chosen = decide(game, playable_actions)
        if len(playable_actions) > 1:
            decisions.append(decision_record(game, candidate.color, playable_actions, chosen))
        return chosen

    candidate.decide = recorded
    game = Game(
        players,
        seed=seed,
        discard_limit=GAME_SETTINGS["discard_limit"],
        vps_to_win=GAME_SETTINGS["vps_to_win"],
        catan_map=build_map(GAME_SETTINGS["map_type"]),
    )
    with contextlib.redirect_stdout(io.StringIO()):
        game.play()
    return {
        "candidate": task["candidate"],
        "index": task["index"],
        "seed": seed,
        "won": game.winning_color() == candidate.color,
        "decisions": decisions,
    }


def make_tasks(candidates, num_games, seed=230):
    """One task per recorded game, for play_many(tasks, workers, play=play_recorded)."""
    return [
        {"candidate": c, "index": i, "seed": game_seed(seed, c, "F-agreement", i)}
        for c in candidates
        for i in range(num_games)
    ]


def run(candidate, num_games, seed=230, workers=None):
    """Play `num_games` recorded games; returns their records sorted by index."""
    tasks = make_tasks([candidate], num_games, seed)
    records = list(play_many(tasks, workers, play=play_recorded))
    return sorted(records, key=lambda r: r["index"])


def costly_per_game(records):
    """Average number of VP- or production-tier disagreements per game."""
    costly = sum(d["tier"] in ("VP", "production") for r in records for d in r["decisions"])
    return costly / len(records)


def summarize(decisions):
    """One row per group (what F would do) plus an "all" row.

    agree: share of decisions where the candidate's move is as good as F's best.
    right_type: share of disagreements where the candidate chose F's kind of move
        (e.g. a settlement, but on another node).
    costly: share of all costly disagreements (VP or production tier) in this group.
    """
    by_group = defaultdict(list)
    for d in decisions:
        by_group[d["group"]].append(d)
    total_costly = sum(d["tier"] in ("VP", "production") for d in decisions) or 1
    rows = []
    for group, ds in sorted(by_group.items(), key=lambda kv: -len(kv[1])) + [("all", decisions)]:
        wrong = [d for d in ds if not d["agree"]]
        tiers = {name: sum(d["tier"] == name for d in wrong) for name, _ in TIERS}
        rows.append({
            "group": group,
            "decisions": len(ds),
            "share": len(ds) / len(decisions),
            "agree": sum(d["agree"] for d in ds) / len(ds),
            "right_type": sum(d["same_type"] for d in wrong) / len(wrong) if wrong else None,
            **{f"wrong_{name}": n for name, n in tiers.items()},
            "costly": (tiers["VP"] + tiers["production"]) / total_costly,
            "mean_legal": statistics.mean(d["legal"] for d in ds),
        })
    return rows


def agreement_table(rows):
    """Markdown table of summarize() rows."""
    lines = [
        "| F would play | decisions | agrees with F | wrong but right type | "
        "wrong: VP / production / expansion / minor | share of costly mistakes |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        right_type = "n/a" if r["right_type"] is None else f"{r['right_type']:.0%}"
        tiers = " / ".join(str(r[f"wrong_{name}"]) for name, _ in TIERS)
        lines.append(
            f"| {r['group']} | {r['decisions']} ({r['share']:.0%}) | {r['agree']:.0%} | "
            f"{right_type} | {tiers} | {r['costly']:.0%} |"
        )
    return "\n".join(lines)
