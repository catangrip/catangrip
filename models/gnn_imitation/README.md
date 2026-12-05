# gnn_imitation: GNN imitation of `F`

*Erik Kizior.* Stage 1 of CatanGRIP: a graph network trained to copy Catanatron's
`ValueFunctionPlayer` (`F`), and the starting point of PPO.

- **Data:** `il_f4_v2`, 40,000 games of four `F` bots (`configs/datasets/il_f4_v2.toml`), split by game
  80/10/10.
- **Network:** 4 rounds of message passing at width 128 over the 54 intersections; 376,296 parameters.
  See `catangrip/imitation/gnn.py` and the paper's Methods section.
- **Training:** `action_balanced` move weighting, value target "won", 10 epochs, Adam 3e-4, batch 512,
  seed 230. `best.pt` is epoch 10, the lowest validation loss (it was still falling).

  ```bash
  python scripts/train/train_imitation.py data/raw/il_f4_v2 --architecture gnn --hidden-size 128 \
      --num-layers 4 --policy-strategy action_balanced --value-target win --epochs 10 --seed 230
  ```

- **Test set** (3,939 games, 1.30M moves; `test_metrics.json`): agrees with `F`'s move 96.75% of the
  time (top-3 99.65%), policy cross-entropy 0.0756, value Brier score 0.130. Per-epoch metrics are in
  `metrics.jsonl`.
- **Play:** 23.2% vs 3x `F` and 17.4% vs 3x `AB` alone; 31.6% / 22.2% with one-move search
  (`LA:…:0.25`); 36.7% / 25.1% with turn search (`TS:…:0.25:8:3`). 1,600 games per cell,
  `results/final_table/`.
