"""The action space every model uses: Catanatron's 370 actions, relative to the acting player.

    from catangrip.encoding.actions import ACTIONS, legal_mask_for_game, decode_action

    mask = legal_mask_for_game(game, color)       # (370,) bool, the legal actions right now
    action = decode_action(index, game, color)    # index 0..369 -> a Catanatron Action

Catanatron's gym action space (catanatron.gym.envs.action_space) names robber victims by
absolute color (RED, BLUE, ...), while the state encoding (catangrip.encoding.v1) names players
by seat relative to the mover (P0 = mover, P1 = next in turn order, ...). Here a MOVE_ROBBER
victim is relative too, so it lines up with the inputs: COLORS[k] stands for "the player k
seats after the mover", whatever their real color. Every other action is unchanged.

The raw datasets store absolute indices (ACTION column); relative_action() converts them, using
the game's seating from its JSON log. ACTION_ENCODING names this scheme; checkpoints store it
and loading checks it, so don't change the string.

Originally Deepro's (catangrip/imitation/data.py, model.py), which re-export these.
"""

import numpy as np
from catanatron.gym.envs.action_space import from_action_space, get_action_array, to_action_space
from catanatron.models.enums import ActionType
from catanatron.models.player import Color

COLORS = tuple(Color)
ACTIONS = get_action_array(COLORS, "BASE")
ACTION_INDEX = {action: i for i, action in enumerate(ACTIONS)}
ACTION_ENCODING = "deepro_actor_relative_v1"
NUM_ACTIONS = len(ACTIONS)  # 370


def relative_action(index, seating, actor_seat, inverse=False):
    """Translate absolute victim colors to relative player slots (or back, with inverse=True).

    seating: color values in turn order, e.g. ["WHITE", "BLUE", "RED", "ORANGE"].
    Relative slot zero uses COLORS[0] as a symbol, regardless of actual color.
    Other action parameters (board locations and resources) are unchanged.
    """
    kind, value = ACTIONS[int(index)]
    if kind == ActionType.MOVE_ROBBER:
        tile, victim = value
        if victim is not None:
            if inverse:
                victim = Color(seating[(actor_seat + COLORS.index(victim)) % 4])
            else:
                victim = COLORS[(seating.index(victim.value) - actor_seat) % 4]
        return ACTION_INDEX[(kind, (tile, victim))]
    return int(index)


def legal_mask_for_game(game, color):
    """Map live legal actions into the actor-relative vocabulary: (370,) bool."""
    seating = [c.value for c in game.state.colors]
    seat = seating.index(color.value)
    mask = np.zeros(NUM_ACTIONS, dtype=bool)
    for action in game.playable_actions:
        absolute = to_action_space(action, COLORS, "BASE")
        mask[relative_action(absolute, seating, seat)] = True
    return mask


def decode_action(index, game, color):
    """Convert a relative action index back into a live Catanatron Action."""
    seating = [c.value for c in game.state.colors]
    seat = seating.index(color.value)
    absolute = relative_action(index, seating, seat, inverse=True)
    return from_action_space(absolute, color, COLORS, "BASE")
