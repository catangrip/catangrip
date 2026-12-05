"""Deepro's policy/value training entry point.

Examples (from the project root):
    python scripts/train/train_imitation.py data/raw/milestone_4p_v1
    python scripts/train/train_imitation.py data/raw/milestone_4p_v1 --policy-strategy advantage_weighted
See docs/imitation.md for setup, strategies, and checkpoint inference.
"""
from catangrip.imitation.train import main

if __name__ == "__main__":
    main()
