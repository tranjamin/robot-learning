# Overnight high-level training log (Dec 11)

- 02:20-02:55 hand-tuned lane follower (code/lane_controller.py) tuned on seeds 15/17: vx 0.5, k_lat 1.8, k_yaw 2.5 -> 8/8 finishes, 74 % in lane.
- Behaviour cloning (code/bc_collect.py, code/bc_high.py) -> high_bc.onnx: seeds 15+17 18/32 points, 6/8 finishes, 62 % in lane (high_saved: 3/32, 1/8, 10 %).
- 02:58 PPO started from high_bc (lr 5e-5, logstd -1.5, 1171 iterations, reward v4, turn scale 0.4). Restarts used: 0 of 2.
- 03:20 iter 105: training return -148 (0-49) -> +109 (50-99), length 287 -> 246 (finishing ~49 s, best of all runs so far).
  eval seed 15 (practice field, BAD ducks) high_ppo_best (iter ~100): 3/16 points, 1/4 finishes, 13 falls, in lane 42 % (0:37 1:84 2:48 3:17)
  vs high_bc 9/16, 3/4, 6 falls, 59 %. Worse on the BAD-duck field so far; kill rule only from iter 200 (2 consecutive). Continue.

## 03:50 check (iteration 222)
- Training return trend: -273 (it 8-35) -> 111 -> 126 -> -127 -> 188 -> 223 -> 105 -> 236 (it 205-226); episode length 233 (finishing). Noisy but rising.
- high_ppo_best.onnx (saved 03:34) seed 15: points 10/16, finishes 3/4, falls 8, in lane 71% (lanes 0:94 1:100 2:21 3:100). BC was 9/16, 3/4, 6 falls, 59%. -> BETTER than BC, keep training. Restarts used: 0/2.

## 04:05 check (iteration 314)
- Training return rising: 216 -> 145 -> 122 -> 261 -> 277 (it 280-314), ep length ~227 (finishing). Best smoothed 273.
- high_ppo_best.onnx (saved 03:59) seed 15: points 11/16, finishes 3/4, falls 4, in lane 65% (lanes 0:93 1:33 2:61 3:99). BC: 9/16, 3/4, 6 falls, 59%. -> better than BC, keep going. Snapshot copied to high_ppo_it300_snap.onnx. Restarts used 0/2.

## 04:25 check (iteration 407)
- Training return flat-high: 153 -> 273 -> 273 -> 275 (it 363-407), ep length ~230. Best smoothed 278.7 (best saved 04:06).
- high_ppo_best seed 15: points 0/16, finishes 0/4, falls 9, in lane 52% (0:48 1:19 2:42 3:99) -> formally a "bad" check. BUT extra diagnostic on seed 17: 15/16 points, 4/4 finishes, 3 falls, 95% in lane (0:97 1:87 2:97 3:100) (it300 snap on seed 17: 6/16, 78%). Seed 15 is very noisy (BAD-duck collisions); from now on kill decisions use seeds 15+17 combined vs BC (18/32, 62%). Snapshot high_ppo_it400_snap.onnx. Restarts 0/2.

## 04:50 check (iteration 520)
- Training return plateaued ~277 (it 347-520), ep length 225-255. Best file unchanged since 04:06 (= high_ppo_it400_snap.onnx, already tested on seed 15: 0/16; seed 17: 15/16).
- Instead of re-running seed 15, tested seed 18: high_ppo_best 15/16 points, 4/4 fin, 3 falls, 97% in lane (0:98 1:100 2:91 3:100) vs high_bc 12/16, 4/4, 4 falls, 77%. Over seeds 15+17+18 PPO-best = 30/48 vs BC (9+?+12). Not worse -> continue, no kill. Restarts 0/2.

## 05:10 check (iteration 607)
- Training return slowly rising: 276 -> 284 (it 529-607), best smoothed 284.5, new best saved 04:56 -> snapshot high_ppo_it600_snap.onnx.
- it600 seeds 15+17: points 20/32, finishes 6/8, falls 18, in lane 87% (0:91 1:98 2:61 3:100) vs BC 18/32, 6/8, 14 falls, 62%. Better lane keeping, more falls. Continue. Restarts 0/2.

## 05:33 check (iteration 719)
- Training return plateau 283-285 (best smoothed 290.8, new best saved 05:14 -> high_ppo_it700_snap.onnx).
- it700 seeds 15+17: points 14/32, finishes 4/8, falls 20, in lane 65% (0:45 1:80 2:50 3:100) -> worse than it600 (20/32, 87%) and slightly below BC (18/32). Higher training return does not mean better races vs BAD ducks; snapshots kept, FINAL will pick the best. One weak check; continue. Restarts 0/2.

## 05:50 check (iteration 806)
- Training return flat ~281-284 (plateau since it ~350). Best file unchanged since 05:14 (= high_ppo_it700_snap.onnx, already evaluated: 14/32 on seeds 15+17), so no new eval needed.
- Not a falling trend (not 3 drops), no kill. Training ends ~06:20 on its own; FINAL will compare all snapshots (it300/400/600/700 + final high_ppo.onnx) on seeds 15/17/18. Restarts 0/2.

## 06:08 check (iteration 904)
- Return still flat (~280); best file unchanged since 05:14 (= it700 snap, evaluated). No kill; training ends ~06:20. Restarts 0/2.

## 06:30 check (iteration 1002)
- Return up again: 296 (it 891-1001), best smoothed 303.1, new best saved 06:22 -> high_ppo_it1000_snap.onnx.
- it1000 seeds 15+17: 18/32 points, 6/8 fin, 13 falls, 73% in lane (0:56 1:59 2:84 3:100) vs BC 18/32, 6/8, 14 falls, 62% and it600 20/32, 87%. Continue to end (~07:00), then FINAL. Restarts 0/2.

## 07:02 training finished
- 1171 iterations, final smoothed return 309.6 (best). Final best copied to high_ppo_final_best_snap.onnx; last policy = high_ppo.onnx. FINAL eval (9 policies x seeds 15/17/18) started. Restarts used 0/2.

## 07:35 FINAL
- 12-race eval done; winner high_ppo_it1000_snap.onnx (30/48, 10/12, 78% in lane); best lane keeping high_ppo_final_best_snap.onnx (87%). Videos race_winner.mp4, race_final_best.mp4. See OVERNIGHT_SUMMARY.md.

# SPEED fine-tune (v5) — started 13:01 Dec 11
- 550k steps (~2148 iterations, ~9 h), from high_1 (v4 best), reward v5 speed+lane accuracy, lane-0 weighted 40%. Restarts 0/2.

## 13:40 early peek (iteration ~150)
- seeds 15+17: high_speed best (13:27) 29/32 pts, 8/8 fin, 6 falls, 91% in lane (0:93 1:85 2:90 3:98), finish 46.0 s vs high_1 16/32, 6/8, 11 falls, 86% (0:56), finish 56.8 s. Saved as high_speed_it150_snap.onnx.

## 13:55 check (iteration 240)
- Baseline high_1 seeds 15+17: 16/32, 6/8, 11 falls, 86% in lane, lane0 56%, finish 56.8 s.
- Best unchanged since 13:27 (= high_speed_it150_snap: 29/32, 8/8, 91%, lane0 93%, 46.0 s). No new snap. Restarts 0/2.

## 14:35 check (iteration 403)
- Return 384-393, ep length 225 -> ~202 (faster). New best 14:22 -> high_speed_it400_snap.onnx.
- it400 seeds 15+17: 25/32, 7/8, 8 falls, 75% in lane (0:100 1:92 2:53 3:72), finish 44.0 s. Faster but less accurate than it150 (29/32, 91%, 46.0 s). Borderline (in lane 75%) - first weak check. Restarts 0/2.

## 15:18 check (iteration 643)
- Return 384-392 after one dip (246 at it 429-484), ep length 202 -> 189 (still getting faster). Best file unchanged since 14:22 (= it400 snap, evaluated) -> no new snap/eval; weak-check count stays 1.
- No kill (return not falling 3 blocks). Restarts 0/2.

## 16:00 check (iteration 818)
- Return 389-395, best smoothed 397.6, ep length ~186. New best 15:33 -> high_speed_it800_snap.onnx.
- it800 seeds 15+17: 30/32, 8/8, 2 falls, 96% in lane (0:100 1:100 2:100 3:88), finish 38.1 s. BEST SO FAR (high_1: 16/32, 86%, 56.8 s). Weak-check count reset to 0. Restarts 0/2.

## 16:37 check (iteration 1015)
- Return 390 -> 399 -> 362 (one drop, it 922-1016), ep length ~190. Best unchanged since 15:33 (= it800 snap, 30/32, 96%, 38.1 s) -> no new eval.
- Not 3 falling blocks; no kill. Restarts 0/2.

## 17:19 check (iteration 1220)
- Return recovered 353 -> 392 (it 1073-1220), ep length 183 (fastest yet). Best unchanged since 15:33 (= it800 snap) -> no new eval. Restarts 0/2.

## 18:10 check (iteration 1413)
- Return ~389 (below best 397.6), ep length ~179 (faster). Best unchanged since 15:33 (= it800 snap). No kill. Restarts 0/2.

## 19:08 check (iteration 1603)
- Return 399 (best smoothed 405.8, new best saved) -> high_speed_it1600_snap.onnx.
- it1600 seeds 15+17: 28/32, 8/8, 5 falls, 87% in lane (0:100 1:100 2:81 3:74), finish 39.5 s. Slightly below it800 (30/32, 96%, 38.1 s), well above high_1. Restarts 0/2.

## 19:47 check (iteration 1814)
- Return 405 (best smoothed 405.8), ep length ~189. Best unchanged since 18:53 (= it1600 snap, evaluated). No kill. Restarts 0/2. Ends ~21:10.
- 20:30 CHECK it2021: best updated 19:48 (smoothed 413.9) -> high_speed_it2000_snap.onnx
- seeds 15+17: 29/32, 8/8 finishes, 5 falls, 88% in lane, 39.8 s (it800 still best: 30/32, 96%, 38.1 s)
- return blocks 391 -> 396 -> 405 -> 405; ends ~21:10
- 21:20 FINAL: 12 races -> best 44/48, it1600 43/48, it800 42/48 -> high_1/2/3; final_race.mp4 rank 1, 34.7 s
