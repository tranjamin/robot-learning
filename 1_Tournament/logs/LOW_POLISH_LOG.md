
## Low polish run (started 2026-12-11 23:55)
- T1/LowGatedCourseRes-v0: course terrain + residual 0.25 rad on base_walker (outputs 15-28), reward v5 (alive 2.5, fall -20, tilt -2, residual -0.5), 20 s episodes, from gated_v4_best (= low.onnx); 7M steps, lr 1e-4
- baseline high_1 + low.onnx, 12 races: 44/48, 12/12, 6 falls, 90%, 39.0 s; with low_2: 37/48, 9 falls
- 00:20 user asked: after the low polish, train high vs BAD ducks -> T1/CustomHighLevelBadSpeed-v0 (reward v6 = v5 + contact -6), code/custom_high_bad_speed.json, starts after LOW FINAL (~06:00), runs to ~10:30
- 01:00 CHECK it529: low_polish_it500_snap (best, smoothed 6696) + high_1, seeds 15+17: 31/32, 8/8, 1 fall, 97% in lane, 38.0 s (baseline low.onnx 29/32, 5 falls, 88%, 39.8 s). Last ~100 it return 6254, success 0.79
- 02:10 CHECK it1015: best unchanged since 00:28 (= it500 snap, smoothed 6696). Return blocks 6498/6446/6243/6247/6094 (falling while plateau boosts raised std 0.14->0.33; success 0.92 recently). 3/3 boosts used -> will stop early ~it1350. Plan: then restart #1 from this run's best, lr 5e-5, std reset -2.0
- 02:50 run 1 stopped early at it1275 (3 boosts, no gain over 6696). TB: return drop = boosts' noise (smoothness -0.02->-0.10, residual -0.01->-0.09, tracking down), falls not worse. Restart #1: from run-1 best (checkpoints_ours/low_polish_r1_best), lr 5e-5, logstd -2.0, no boosts (window 600), 4.8M steps (~06:45). Old: logs/train_low_polish_r1_killed.log, low_polish_r1_killed_best.onnx (= it500 snap), low_polish_r1_last.onnx
- 04:00 CHECK r2 it686: new best (smoothed 6763) -> low_polish_r2_it500_snap; high_1 seeds 15+17: 32/32, 8/8, 1 fall, 98% in lane, 39.0 s (r1 best 31/32, 1 fall, 97%; baseline 29/32, 5 falls). Return blocks 6388/6493/6515/6663 rising
- 04:30 CHECK r2 it1107: best unchanged (= r2_it500 snap, 6763). Blocks 6391/6533/6622/6479/6393 (peak ~it600, slight dip since). Not a kill signal; no boosts, stops after 600 it w/o gain (~it1250)
- 05:30 CHECK r2 it1759: best unchanged (r2_it500 snap, 6763). 500-blocks 6463/6550/6326/6356 (flat, no 3-block fall). Runs to the end ~06:45
- 06:50 LOW FINAL: 12 races w/ high_1: r2 best 47/48, 1 fall, 97%, 38.8 s (low.onnx 44/48, 6 falls). best_policies/: best_high = high_1, best_low = r2 best (ckpt checkpoints_ours/low_polish_best.*). final_race_polished.mp4 rank 1, 36.1 s
- 07:35 BAD CHECK it222: best (saved 06:54, early; smoothed 152) -> high_bad_it200_snap: 31/32, 3 falls, 96%, 38.5 s on 15+17 (baseline high_1+best_low 32/32, 1 fall, 98%, 39.0 s). Return very noisy (-1010..171)
- 08:15 BAD CHECK it413: new best 07:50 (smoothed 201) -> high_bad_it400_snap: 32/32, 2 falls, 97%, 35.8 s on 15+17 (baseline 32/32, 1 fall, 98%, 39.0 s) -> 3 s faster. Return blocks still noisy (-462..8)
- 08:50 BAD CHECK it604: best unchanged (it400 snap). Blocks -9/-73/-1/-36 (less extreme than early -1010/-462, flat)
- 09:30 BAD CHECK it805: best unchanged (it400 snap). Blocks -232/116/-440 (noisy, flat). Ends ~10:05
- 10:20 BAD FINAL (12 races, best low): high_1 47/48 1 fall 97% 38.8 s; bad it200 47/48 3 falls 97% 38.2 s; bad best 46/48 4 falls 94% 36.8 s; bad last 45/48 2 falls; old high_2 46/48 5 falls; old high_3 40/48 9 falls. New: high_1=high_1, high_2=bad it200, high_3=bad best. best_high unchanged
