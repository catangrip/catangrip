"""Tests for scripts/evaluate/accuracy_by_move_type.py, on the pilot dataset if it's present.

Run from the repo root:
    pytest tests/test_accuracy_by_move_type.py
"""

import sys
from pathlib import Path

import pytest

from conftest import tiny_checkpoint

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "evaluate"))
from accuracy_by_move_type import BUILDS, score, table  # noqa: E402

PILOT = REPO_ROOT / "data" / "raw" / "pilot_4p"
pytestmark = pytest.mark.skipif(not PILOT.exists(), reason="pilot dataset not generated")


def test_groups_add_up_and_every_checkpoint_sees_the_same_moves(tmp_path):
    a = tiny_checkpoint(tmp_path / "a.pt")
    b = tiny_checkpoint(tmp_path / "b.pt")
    results, games = score(PILOT, [a, b], split="test", max_games=3)
    assert games >= 1
    for path in results:
        counts = results[path]
        types = {k: v for k, v in counts.items() if k not in ("ALL", "BUILD_*")}
        assert counts["ALL"][0] == sum(v[0] for v in types.values())
        assert counts["BUILD_*"][0] == sum(v[0] for k, v in types.items() if k in BUILDS)
        assert all(0 <= right <= type_right <= n for n, right, type_right in counts.values())
    assert {k: v[0] for k, v in results[str(a)].items()} == {k: v[0] for k, v in results[str(b)].items()}
    assert "BUILD_*" in table(results, games, "test")
