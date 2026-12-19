# Windows results, 26 November to 3 December 2026

Copied from the old Windows copy of this repository on 19 December 2026. Do not mix them with `results/experiments.csv`.

They come from earlier environments. The goalie runs of 3 December used the 18-input goalie environment (commit `5650d2d`), with the per-step distance penalty and a wasted-stance penalty of 0.2. The current goalie environment has 21 inputs, so these models cannot be evaluated on it.

| Run | Result |
|---|---|
| `2026-11-26_131906_keeper_baseline_seed0` | PPO, first keeper environment, 20.2% |
| `2026-12-03_133608_keeper_k1_k1_baseline_seed0` | PPO, keeper with K1 limits, 52.3% |
| `2026-12-03_164306_goalie_step1_3M_seed0` | Stopped early, only the config was saved |
| `2026-12-03_170327_goalie_step1_3M_seed0` | PPO, full goalie task, 12.8% |

The models (`model.zip`) and training logs (`progress.csv`) are not in git. They are still in the Windows copy on the shared drive.
