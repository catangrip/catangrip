"""Tournament harness: random boards, shuffled seats, win rates with 95% confidence intervals.

Importing this package registers our own players with Catanatron's player registry, so the
harness (and its worker processes, which import it) can seat them by code, e.g. "IL:<checkpoint>".
"""

from catangrip.evaluation import players  # noqa: F401  registers "IL"
from catangrip.search import value_player  # noqa: F401  registers "ILV"
from catangrip.search import lookahead  # noqa: F401  registers "LA"
from catangrip.search import turn_search  # noqa: F401  registers "TS"
from catangrip.rl import player as _ppo_player  # noqa: F401  registers "PPO"
