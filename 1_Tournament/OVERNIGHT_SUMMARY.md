# Overnight high-level training — summary (Dec 11, finished 07:35)

## What was done
1. **Hand-tuned lane controller** (`code/lane_controller.py`): steers back to the lane centre from obs `lat_err`/`yaw_err` (vx 0.5, k_lat 1.8, k_yaw 2.5). It already beat every RL policy we had.
2. **Behaviour cloning** (`code/bc_collect.py`, `code/bc_high.py`): copied the controller into a network -> `high_bc.onnx`.
3. **PPO fine-tune from BC** (`code/custom_high.json`, reward v4 "lane first" in `t1_envs.py`), 300k steps = 1171 iterations, 02:58 -> 07:01. No restarts were needed (0/2): the training return rose from -270 to ~310 and never collapsed. Snapshots of the best policy were kept every ~100 iterations.

`low.onnx` was not changed. Nothing was exported; `high_saved.onnx`, `scrimmage/` and `submission/` were not touched.

## Results — practice field (CLEAN + 2 BAD ducks), 12 races each (seeds 15/17/18 x lanes 0-3)

| policy | points /48 | finishes /12 | falls | in lane | lane 0 | lane 1 | lane 2 | lane 3 |
|---|---|---|---|---|---|---|---|---|
| high_saved.onnx (old) | 3 | 1 | 41 | 9% | 15 | 4 | 14 | 4 |
| high_bc.onnx | 30 | 10 | 18 | 66% | 44 | 84 | 65 | 82 |
| high_ppo_it300_snap | 28 | 8 | 13 | 80% | 69 | 72 | 84 | 100 |
| high_ppo_it400_snap | 30 | 8 | 15 | 75% | 73 | 57 | 69 | 100 |
| high_ppo_it600_snap | 30 | 9 | 23 | 82% | 93 | 95 | 50 | 100 |
| high_ppo_it700_snap | 24 | 7 | 25 | 68% | 45 | 82 | 60 | 100 |
| **high_ppo_it1000_snap (WINNER)** | **30** | **10** | **18** | **78%** | 60 | 70 | 88 | 100 |
| high_ppo_final_best_snap | 26 | 10 | 18 | **87%** | 60 | 99 | 94 | 100 |
| high_ppo.onnx (last iteration) | 22 | 8 | 20 | 67% | 47 | 57 | 63 | 100 |

**Winner by the rule (points, then finishes, then in-lane %):** `high_ppo_it1000_snap.onnx` (also copied to `high_winner.onnx`).
It ties BC on points and finishes but stays in lane more (78% vs 66%).

**Best lane keeping:** `high_ppo_final_best_snap.onnx`, 87% in lane (3 of 4 lanes are 94-100%), only 4 points less.
This one is closest to your "stay in the lane 90% of the race" goal. If lane-keeping matters more than points, pick it.

## Videos (seed 15, lane 1)
- `race_winner.mp4`: high_ppo_it1000_snap. Unlucky race: it got pushed out, spent 52 s off lane and timed out (0 points).
- `race_final_best.mp4`: high_ppo_final_best_snap, which finished with 3 points.

Single races vary a lot: the BAD ducks collide, and `low.onnx` falls on course terrain about once every 10 s. Trust the 12-race table over one video.

## What still does not work
- **Lane 0** is still the weakest for most policies (44-73%), except it600 at 93%.
- **Falls:** 13-25 per 12 races. The low policy falls on the course terrain even with gentle commands. This is the main limit now, and no high policy can fully fix it.
- **Training return vs real races:** a higher training return (CLEAN opponents only) did not always mean better races against BAD ducks. That is why the last iteration (`high_ppo.onnx`) is worse than the snapshots.

## Next steps
1. Watch both videos and pick `high_ppo_it1000_snap.onnx` (points) or `high_ppo_final_best_snap.onnx` (lane keeping).
2. Export (from `robot-learning/`), for example: `make export HIGH=1_Tournament/high_ppo_it1000_snap.onnx LOW=1_Tournament/low.onnx ...` (same arguments you used before), then run `make scrimmage`.
3. Stage 2 against BAD ducks (`code/custom_high_bad.json`): only if it is worth it. If so, set `init_from` to this run's checkpoint and use a small lr (2e-5). Most remaining losses are falls/collisions, so expect a small gain.
4. Bigger gain: a low policy that is more stable on course terrain (stage 4 curriculum), but that is a longer job.

Full log of the night: `OVERNIGHT_LOG.md`.

## Clean-up (Dec 11, ~13:05) — files renamed, all other .onnx deleted
| new name | was | notes |
|---|---|---|
| high_1.onnx | high_ppo_final_best_snap.onnx | 87% in lane, 26/48 points (best lane keeping) |
| high_2.onnx | high_ppo_it1000_snap.onnx | 78% in lane, 30/48 points (rule winner) |
| high_3.onnx | high_ppo_it600_snap.onnx | 82% in lane, 30/48 points |
| low_1.onnx (+ identical low.onnx) | low.onnx | current low level |
| low_2.onnx | low_course_best.onnx | course fine-tune (fewer falls, lower get-up success) |
| low_3.onnx | checkpoints_ours/gated_v4_last.onnx | end of stage 3 |
The .cleanrl_model checkpoints (incl. high_bc, high_saved) are still in checkpoints_ours/; checkpoints/ (course files) untouched.
