# ppo_v3: PPO stage 2 (V3), the final agent's network

*Ben Nguyen.* 2M more PPO steps from `models/ppo_run_a/policy.pt`, anchored to it, with a looser KL
penalty and a higher learning rate. Training seed 0.

- **Recipe:** as run A, but KL anchor β = 0.01 (was 0.03) toward run A's policy, and learning rate 2e-4
  (was 1e-4). Both changed at once, so their effects aren't separated.

  ```bash
  python scripts/train/train_ppo.py --run ppo_v3 --init models/ppo_run_a/policy.pt --reward vp \
      --production-reward 1.0 --critic-warmup 30000 --envs 48 --n-steps 1024 --batch-size 2048 \
      --steps 2000000 --save-every 100000 --device auto --opponent-mix "F,F,F=0.85" "F,F,W=0.15" \
      --kl-coef 0.01 --lr 2e-4
  ```

- **Play** (1,600 games per cell, seed 235, `results/final_table/`):

  | Player | vs 3x `F` | vs 3x `AB` |
  |---|---|---|
  | `IL:models/ppo_v3/policy.pt` (alone) | 41.2% | 28.2% |
  | `LA:models/ppo_v3/policy.pt:0.25` | 43.9% | 32.4% |
  | **`TS:models/ppo_v3/policy.pt:0.25:8:3` (the final agent)** | **45.1%** | **38.8%** |

  The 41.2% alone is likely a few points high by chance: on 800 other games (seed 236) this checkpoint
  won 34.9%, and over both sets 39.1%. See the paper's Figure 1.
