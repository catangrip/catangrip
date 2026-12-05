# ppo_run_a: PPO stage 1 ("run A")

*Ben Nguyen.* PPO fine-tuning of `models/gnn_imitation/best.pt` against Catanatron's bots, with a KL
penalty toward the imitation policy.

- **Recipe:** 2M steps; training tables 85% three `F` bots and 15% `F, F, W`; reward ±1 for a win or
  loss plus 0.1 per victory point plus production shaping; KL anchor β = 0.03 toward the imitation
  policy; learning rate 1e-4; critic trained alone for the first 30k steps; 48 parallel games, batch
  2,048. About 66 minutes on a 64-vCPU machine with one L4 GPU.

  ```bash
  python scripts/train/train_ppo.py --run ppo_run_a --init models/gnn_imitation/best.pt \
      --opponent-mix "F,F,F=0.85" "F,F,W=0.15" --kl-coef 0.03 --production-reward 1.0 \
      --critic-warmup 30000 --lr 1e-4 --envs 48 --batch-size 2048 --steps 2000000 --save-every 100000 --device cuda
  ```

- **Play:** 28.4% vs 3x `F` alone (1,600 games, seed 235, `results/training_curve/`). On earlier test
  games it won 29.8% alone and 37.7% with one-move search (`LA:…:0.25`), and 27.0% vs 3x `AB` with
  one-move search (3,200 games): see `docs/reinforcement_learning.md`.
- **Used as:** the starting point and KL anchor of `ppo_v3` and `ppo_v3_seed1`.
