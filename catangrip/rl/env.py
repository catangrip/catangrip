"""4-player Catan as a Gymnasium environment: our agent against three Catanatron bots.

    from catangrip.rl.env import CatanEnv
    env = CatanEnv(opponents=("F", "F", "F"), reward="vp")
    env = CatanEnv(opponents=[(("F", "F", "F"), 0.6), (("F", "F", "W"), 0.4)])   # opponent mix
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(action)   # action: 0..369
    env.action_masks()                                            # for sb3-contrib MaskablePPO

Inputs and outputs are the ones every model in the repo uses, so a network trained by
imitation can act here unchanged:
- observation: catangrip.encoding.v1 features from the agent's view, normalized as
  (x - mean) / std with the mean and std stored in an imitation checkpoint (by default the
  published action_balanced model's, i.e. the statistics of the milestone_4p_v1 dataset);
- action: an index into catangrip.encoding.actions (robber victims relative to the agent);
- action_masks(): the legal actions right now, from legal_mask_for_game().

Games are set up like the evaluation harness (catangrip/evaluation/harness.py): random BASE
map, 10 VPs to win, discard limit 7, seats shuffled by Catanatron. The agent is RED.

Rewards:
- "win": +1 if the agent wins, -1 if someone else does, 0 otherwise (only at the end).
- "vp":  the same, plus vp_reward for every victory point the agent gains, so it gets
         feedback long before the game ends (losing a VP, e.g. Longest Road, costs it back).
- production_reward > 0 adds potential-based shaping (Ng, Harada & Russell 1999) with the
  agent's expected production per dice roll as the potential, the same production measure
  ValueFunctionPlayer (F) scores positions with. A move that raises production is rewarded at
  once, instead of only through the VPs it leads to much later. The potential is taken to 0
  when the game ends, so the shaping rewards add up to a constant over any game and don't
  change which strategy is best: they only make good building moves easier to learn.
"""

import random

import gymnasium as gym
import numpy as np
from catanatron import Color, Game
from catanatron.game import TURNS_LIMIT
from catanatron.models.map import build_map
from catanatron.models.player import Player
from catanatron.features import build_production_features
from catanatron.players import REGISTRY
from catanatron.players.value import value_production
from catanatron.state_functions import get_actual_victory_points

from catangrip.encoding import v1
from catangrip.encoding.actions import NUM_ACTIONS, decode_action, legal_mask_for_game

AGENT_COLOR = Color.RED
OPPONENT_COLORS = tuple(Color)[1:4]
GAME_SETTINGS = {"vps_to_win": 10, "discard_limit": 7}
# Normalization statistics come from this checkpoint unless another one is given.
DEFAULT_STATS_CHECKPOINT = "models/gnn_imitation/best.pt"
_PRODUCTION_FEATURES = build_production_features(True)  # robber-aware, as F uses it


def checkpoint_stats(path):
    """(mean, std) of the features, float32 (1002,), as stored in an imitation checkpoint."""
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(checkpoint["feature_columns"]) != v1.COLUMNS:
        raise ValueError(f"{path} was trained on different features than catangrip.encoding.v1")
    stats = checkpoint["statistics"]
    return np.asarray(stats["mean"], dtype=np.float32), np.asarray(stats["std"], dtype=np.float32)


class _AgentSeat(Player):
    """Holds the agent's seat. The environment makes its moves, so decide() is never called."""

    def decide(self, game, playable_actions):
        raise RuntimeError("CatanEnv makes the agent's moves; this player should never be asked")


def parse_opponent_mix(specs):
    """["F,F,F=0.6", "F,F,W=0.4"] -> [(("F", "F", "F"), 0.6), (("F", "F", "W"), 0.4)]."""
    pool = []
    for spec in specs:
        table, _, weight = spec.partition("=")
        pool.append((tuple(table.split(",")), float(weight or 1)))
    return pool


class CatanEnv(gym.Env):
    """opponents: three bot codes for every game, or a list of (three codes, weight) pairs to draw
    a new table from at every reset (an opponent mix).

    raw_observations=True returns v1.features unnormalized, for policies that normalize inside
    the network (catangrip.rl.net_policy: the GNN, CNN and MLP imitation networks)."""

    def __init__(self, opponents=("R", "R", "R"), reward="win", vp_reward=0.1, stats=None, production_reward=0.0,
                 raw_observations=False):
        # Registers our own players (IL:, LA:, TS:, ...) so they can sit at the training tables,
        # e.g. "F,F,IL:<checkpoint>". Imported here: catangrip.evaluation imports catangrip.rl.
        import catangrip.evaluation  # noqa: F401

        if isinstance(opponents[0], str):
            opponents = [(tuple(opponents), 1.0)]
        if any(len(table) != 3 for table, _ in opponents):
            raise ValueError("4-player games: give exactly three opponent bot codes per table")
        if reward not in ("win", "vp"):
            raise ValueError(f"reward must be 'win' or 'vp', got {reward!r}")
        self.tables = [tuple(table) for table, _ in opponents]
        weights = np.array([w for _, w in opponents], dtype=float)
        self.table_weights = weights / weights.sum()
        self.opponents = self.tables[0]
        self.reward_kind = reward
        self.vp_reward = vp_reward
        self.production_reward = production_reward
        self.raw_observations = raw_observations
        if raw_observations:
            self.mean, self.std = 0.0, 1.0
        else:
            self.mean, self.std = stats if stats is not None else checkpoint_stats(DEFAULT_STATS_CHECKPOINT)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (v1.NUM_FEATURES,), np.float32)
        self.action_space = gym.spaces.Discrete(NUM_ACTIONS)
        self.game = None

    def _observe(self):
        x = v1.features(self.game, AGENT_COLOR)
        if self.raw_observations:
            return x.astype(np.float32)
        return ((x - self.mean) / self.std).astype(np.float32)

    def _game_over(self):
        return self.game.winning_color() is not None or self.game.state.num_turns >= TURNS_LIMIT

    def _play_opponents(self):
        """Let the bots move until it's the agent's decision or the game is over."""
        while not self._game_over() and self.game.state.current_color() != AGENT_COLOR:
            self.game.play_tick()

    def _production(self):
        """Expected resource cards per dice roll (robber included) plus F's bonus for variety."""
        return value_production(_PRODUCTION_FEATURES(self.game, AGENT_COLOR), "P0")

    def action_masks(self):
        if self._game_over():
            return np.ones(NUM_ACTIONS, dtype=bool)  # never used: the episode is already over
        return legal_mask_for_game(self.game, AGENT_COLOR)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.opponents = self.tables[self.np_random.choice(len(self.tables), p=self.table_weights)]
        game_seed = int(self.np_random.integers(2**62))
        # Map generation and the bots use the global RNGs; Game(seed=...) covers dice, dev
        # cards and seat order. Same as the evaluation harness and generate_dataset.py.
        random.seed(game_seed)
        np.random.seed(game_seed % 2**32)
        players = [_AgentSeat(AGENT_COLOR)] + REGISTRY.build_all(list(self.opponents), list(OPPONENT_COLORS))
        self.game = Game(players, seed=game_seed, catan_map=build_map("BASE"), **GAME_SETTINGS)
        self.vps = 0
        self._play_opponents()
        self.potential = self._production() if self.production_reward else 0.0
        return self._observe(), {}

    def step(self, action):
        self.game.execute(decode_action(int(action), self.game, AGENT_COLOR))
        self._play_opponents()

        winner = self.game.winning_color()
        terminated = winner is not None
        truncated = not terminated and self.game.state.num_turns >= TURNS_LIMIT
        reward = 0.0
        if terminated:
            reward = 1.0 if winner == AGENT_COLOR else -1.0
        if self.reward_kind == "vp":
            vps = get_actual_victory_points(self.game.state, AGENT_COLOR)
            reward += self.vp_reward * (vps - self.vps)
            self.vps = vps
        if self.production_reward:
            potential = 0.0 if (terminated or truncated) else self._production()
            reward += self.production_reward * (potential - self.potential)
            self.potential = potential
        info = {}
        if terminated or truncated:
            info = {"won": winner == AGENT_COLOR, "final_vps": get_actual_victory_points(self.game.state, AGENT_COLOR),
                    "table": "".join(self.opponents)}
        return self._observe(), reward, terminated, truncated, info
