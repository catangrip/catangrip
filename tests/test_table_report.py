import csv
import importlib.util
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("table_report", ROOT / "scripts" / "evaluate" / "table_report.py")
table_report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(table_report)


def write_summary(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["candidate", "opponent", "games", "wins", "win_rate"])
        w.writeheader()
        for c, o, wins, games in rows:
            w.writerow({"candidate": c, "opponent": o, "games": games, "wins": wins, "win_rate": wins / games})


def test_z_test_matches_hand_computation():
    # 1139/3200 vs 434/1600: round 2's final agent against last night's, vs 3x AB.
    assert math.isclose(table_report.z_test(1139, 3200, 434, 1600), 5.89, abs_tol=0.01)
    assert math.isnan(table_report.z_test(0, 0, 1, 10))


def test_groups_split_tables_by_strength_and_ab_count():
    g = table_report.groups(["AB", "F+AB+W", "F", "R+W+VP", "W"])
    assert g["tables with F or AB"] == ["AB", "F+AB+W", "F"]
    assert g["3 AB at the table"] == ["AB"]
    assert g["0 AB at the table"] == ["F"]
    assert g["weak tables (R, W, VP only)"] == ["R+W+VP", "W"]


def test_report_pools_and_flags(tmp_path):
    path = tmp_path / "summary.csv"
    write_summary(path, [
        ("TS:x", "F+AB+W", 450, 900), ("TS:x", "W", 99, 100),
        ("AB", "F+AB+W", 300, 900), ("AB", "W", 99, 100),
        ("F", "F+AB+W", 250, 900), ("F", "W", 98, 100),
    ])
    cells, order = table_report.load([path])
    text = table_report.report(cells, order, "TS:x", ["AB", "F"])
    row = next(line for line in text.splitlines() if line.startswith("| F+AB+W"))
    assert "50.0%" in row and row.rstrip(" |").endswith("yes")
    weak = next(line for line in text.splitlines() if line.startswith("| 3x W"))
    assert weak.rstrip(" |").endswith("no")  # 99% vs 99%: no evidence either way
    assert "**all tables** (2)" in text
