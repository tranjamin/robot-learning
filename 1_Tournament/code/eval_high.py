"""Practice-field evaluation of high policies with low.onnx: points, finishes, falls, in-lane % per lane.
    python code/eval_high.py high_bc.onnx high_saved.onnx --seeds 15 17"""
import argparse, json, sys
import numpy as np
sys.path.insert(0, ".")
from concurrent.futures import ProcessPoolExecutor

def run(job):
    from evaluate_tournament import race_once, load_student_policy
    pol, seed, lane, low = job
    r = race_once(load_student_policy("onnx", pol), seed, lane, low=low)
    return r["points"], r["student"]

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("policies", nargs="+"); p.add_argument("--seeds", type=int, nargs="+", default=[15, 17])
    p.add_argument("--low", default="low.onnx"); p.add_argument("--json", default=None)
    a = p.parse_args(); out = {}
    for pol in a.policies:
        jobs = [(pol, s, l, a.low) for s in a.seeds for l in range(4)]
        with ProcessPoolExecutor(4) as ex:
            res = list(ex.map(run, jobs))
        race_s = [s["time_s"] or 85.0 for _, s in res]; lv = [s["lane_violation_s"] for _, s in res]
        tot = dict(points=sum(p for p, _ in res), finishes=sum(s["status"] == "finish" for _, s in res), races=len(res),
                   falls=sum(s["falls"] for _, s in res), in_lane=100 * (1 - sum(lv) / sum(race_s)),
                   progress=float(np.mean([s["progress_m"] for _, s in res])),
                   fin_time=float(np.mean([s["time_s"] for _, s in res if s["status"] == "finish"] or [float("nan")])),
                   per_lane={l: 100 * (1 - sum(lv[i] for i, j in enumerate(jobs) if j[2] == l) /
                                       sum(race_s[i] for i, j in enumerate(jobs) if j[2] == l)) for l in range(4)})
        out[pol] = tot
        print(f"{pol:42s} points {tot['points']:2d}/{4*len(res)}  finishes {tot['finishes']}/{len(res)}  falls {tot['falls']:3d}  "
              f"in lane {tot['in_lane']:4.0f}%  progress {tot['progress']:4.1f} m  finish time {tot['fin_time']:5.1f} s  per lane " +
              " ".join(f"{l}:{v:.0f}%" for l, v in tot["per_lane"].items()), flush=True)
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
