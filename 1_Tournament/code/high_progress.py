"""How is the high-level fine-tune going? Reads the training log; optionally races the best policy so far.

    python code/high_progress.py                 # training curve from train_high_v2.log
    python code/high_progress.py --race          # + one practice race of high_v2_best.onnx (about 1.5 min)
    python code/high_progress.py --race --lanes 0 1 2 3   # one race per lane, in parallel (about 2-3 min)

Episode length tells you whether the duck finishes: an episode only ends early when the duck finishes
(the time limit is 500 steps = 100 s). Shorter = finishing more often / faster.
"""
import argparse
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
LINE = re.compile(r"iter\s+(\d+)/(\d+) \| step\s+(\d+) \| episodes\s+(\d+) \| return\s+(-?[\d.]+) \| length\s+([\d.]+)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", default=str(HERE / "train_high_v2.log"))
    p.add_argument("--race", action="store_true", help="race high_v2_best.onnx once (seed 15, lane 0)")
    p.add_argument("--policy", default=str(HERE / "high_v2_best.onnx"))
    p.add_argument("--lanes", type=int, nargs="+", default=[0], help="race once in each of these lanes")
    p.add_argument("--seed", type=int, default=15)
    args = p.parse_args()

    text = Path(args.log).read_text(errors="ignore")
    rows = [tuple(float(x) for x in m.groups()) for m in LINE.finditer(text)]
    last = re.findall(r"iter\s+(\d+)/(\d+) \| step\s+(\d+).*SPS (\d+)", text)
    if not last:
        print("no iterations logged yet")
        return
    it, n_it, step, sps = map(int, last[-1])
    eta_h = (n_it - it) * (step / max(it, 1)) / max(sps, 1) / 3600
    print(f"iteration {it}/{n_it} ({100 * it / n_it:.0f} %), step {step}, {sps} steps/s, about {eta_h:.1f} h left")
    if rows:
        r = np.array(rows)
        chunks = np.array_split(r, min(8, len(r)))
        print(f"\n{'iterations':>12} {'return':>9} {'ep. length':>11}   (length < 500 = finishing)")
        for c in chunks:
            print(f"{int(c[0, 0]):5d}-{int(c[-1, 0]):<6d} {c[:, 4].mean():9.1f} {c[:, 5].mean():11.1f}")
    bests = re.findall(r"new best smoothed return (-?[\d.]+)", text)
    print(f"\nbest smoothed return so far: {bests[-1] if bests else 'none yet (exports start after iteration 50)'}")
    if "Traceback" in text or "Error" in text.split("warm start")[-1]:
        print("WARNING: the log contains an error, look at the end of it")

    if args.race:
        if not Path(args.policy).exists():
            print(f"{args.policy} does not exist yet")
            return
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=len(args.lanes)) as ex:
            results = list(ex.map(_race, [(args.policy, args.seed, lane) for lane in args.lanes]))
        print(f"\nraces of {Path(args.policy).name} (seed {args.seed}), one per lane (goal: in lane >= 90 %):")
        print(f"{'lane':>4} {'status':>8} {'progress':>10} {'in lane':>8} {'out of lane':>12} {'falls':>6} {'adj. time':>10}")
        for lane, s in zip(args.lanes, results):
            race_s = s["time_s"] if s["time_s"] is not None else 85.0      # timeouts ran the full 85 s
            in_lane = 100.0 * max(0.0, 1.0 - s["lane_violation_s"] / race_s)
            adj = "-" if s["adjusted_time_s"] is None else f"{s['adjusted_time_s']:.1f} s"
            print(f"{lane:>4} {s['status']:>8} {s['progress_m']:>6.1f}/13.5 {in_lane:>7.0f}% {s['lane_violation_s']:>10.1f} s "
                  f"{s['falls']:>6} {adj:>10}")


def _race(job):
    """One practice race (in a worker process): the student's result dict."""
    import sys
    sys.path.insert(0, str(HERE))
    from evaluate_tournament import load_student_policy, race_once
    policy, seed, lane = job
    return race_once(load_student_policy("onnx", policy), seed=seed, lane=lane, low=str(HERE / "low.onnx"))["student"]


if __name__ == "__main__":
    main()
