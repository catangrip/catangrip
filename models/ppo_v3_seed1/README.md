# ppo_v3_seed1: the V3 recipe with training seed 1

*Erik Kizior.* A repeat of `ppo_v3`'s recipe from the same starting point (`models/ppo_run_a/policy.pt`)
with `--seed 1`, to see how much the result depends on the training seed. This is the final `policy.pt`
after 2M steps; no checkpoint was picked.

```bash
python scripts/train/train_ppo.py --run ppo_v3_seed1 --init models/ppo_run_a/policy.pt --reward vp \
    --production-reward 1.0 --critic-warmup 30000 --envs 48 --n-steps 1024 --batch-size 2048 \
    --steps 2000000 --save-every 100000 --device auto --opponent-mix "F,F,F=0.85" "F,F,W=0.15" \
    --kl-coef 0.01 --lr 2e-4 --seed 1
```

**Play** (1,600 games per cell, seed 235, `results/v3_seed1/`):

| Player | vs 3x `F` | vs 3x `AB` |
|---|---|---|
| `IL:` (alone) | 34.8% | 26.3% |
| `LA:…:0.25` | 42.9% | 32.8% |
| `TS:…:0.25:8:3` | 46.2% | 34.9% |

Alone it is weaker than seed 0 against `F`; with turn search the two seeds are within noise against `F`
and 3.9 points apart against `AB`.
