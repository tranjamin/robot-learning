"""Practice evaluator: race your high-level + low-level policy against the practice field in every lane.

384.195 Robot Learning, Tournament 1.

The practice field is the CLEAN reference duck and the two BAD ducks. Expect to race in
any lane, so this evaluator uses all four.

    python evaluate_tournament.py --policy high.onnx                       # low level: base_walker
    python evaluate_tournament.py --policy high.onnx --low low.onnx        # ... with your own low level
    python evaluate_tournament.py --policy submission                      # exported folder (high.onnx + low.onnx)
    python evaluate_tournament.py --policy submission --seeds 1 2 3 4 5 --workers 8
    python evaluate_tournament.py --policy high.onnx --viz                 # every race for the 3D viewer
    python evaluate_tournament.py --policy high.onnx --video race.mp4

Points per race use the handout's table: 1st 4, 2nd 3, 3rd 2, 4th 1, not finished 0.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from env_tournament import N_DUCKS, PRACTICE_FIELD, ViennaTournamentEnv

POINTS = (4, 3, 2, 1)


def load_student_policy(algo, path="high.onnx"):
    """High-level policy_fn(obs16) -> action3 for: 'baseline' (zeros), a high.onnx, or a submission folder."""
    if algo == "baseline":
        return lambda obs: np.zeros(3, dtype=np.float32)
    from submission import load_high_policy

    path = Path(path)
    return load_high_policy(path / "high.onnx" if path.is_dir() else path)


def resolve_low(policy, low=None):
    """The low-level policy to race with: --low if given, else the submission folder's low.onnx, else base_walker."""
    if low is not None:
        return low
    if isinstance(policy, (str, Path)) and Path(policy).is_dir():
        return str(Path(policy) / "low.onnx")
    return None


def race_once(policy_fn, seed, lane, low=None, video_path=None, viz_dir=None, label="Student vs practice field"):
    """One practice race; returns the result dict for the student's lane plus all entries."""
    env = ViennaTournamentEnv(lane=lane, low_level=low, record_trace=bool(viz_dir),
                              render_mode="rgb_array" if video_path else None)
    obs, _ = env.reset(seed=int(seed))
    frames = [env.render()] if video_path else []
    done, ep_ret = False, 0.0
    while not done:
        obs, rew, term, trunc, _ = env.step(policy_fn(obs))
        frames.extend(env._last_subframes)
        ep_ret += rew
        done = term or trunc
    rank, entries = env.finish_remaining_opponents()
    if viz_dir:
        env.export_visualizer_trace(viz_dir, label=f"{label} (seed {seed}, lane {lane})")
    if video_path and frames:
        import imageio.v2 as imageio

        imageio.mimsave(video_path, frames, fps=25)
        print(f"Saved race video ({len(frames)} frames, 25 fps, real time) -> {video_path}")
    env.close()
    me = entries[lane]
    points = POINTS[rank - 1] if me["status"] == "finish" else 0
    return {"seed": int(seed), "lane": int(lane), "rank": int(rank), "points": points, "return": float(ep_ret),
            "student": me, "entries": entries}


def _worker(args):
    algo, ckpt, low, seed, lane, viz_dir, label = args
    return race_once(load_student_policy(algo, ckpt), seed, lane, low=low, viz_dir=viz_dir, label=label)


def run_id(seed, lane):
    return f"seed{seed}_lane{lane}"


def write_run_index(viz_root, items, title):
    """visualizer/runs/index.json: the race list behind the viewer's "Race" selector."""
    runs_dir = Path(viz_root) / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / "index.json").write_text(json.dumps({"title": title, "runs": items}, indent=2) + "\n")
    return runs_dir / "index.json"


def _practice_label(run):
    me = run["student"]
    res = f"{me['adjusted_time_s']:.1f} s" if me["status"] == "finish" else me["status"]
    return f"Seed {run['seed']} · lane {run['lane']} · #{run['rank']} ({res}, {run['points']} pts)"


def print_race(run):
    me = run["student"]
    print(f"\n=== seed {run['seed']} | lane {run['lane']} | student rank #{run['rank']} | {me['status'].upper()} "
          f"| points {run['points']} | return {run['return']:.1f} ===")
    print(f"{'Duck':<18} {'Lane':<4} {'Rank':<4} {'Status':<8} {'Raw(s)':<8} {'Lane(s)':<8} {'TD':<3} "
          f"{'Falls':<5} {'Pen(s)':<8} {'Adj(s)':<8}")
    for e in sorted(run["entries"], key=lambda x: x["rank"]):
        raw = f"{e['time_s']:.2f}" if e["time_s"] is not None else "--"
        adj = f"{e['adjusted_time_s']:.2f}" if e["adjusted_time_s"] is not None else "--"
        print(f"{e['name']:<18} {e['lane']:<4} {e['rank']:<4} {e['status']:<8} {raw:<8} {e['lane_violation_s']:<8.2f} "
              f"{e['takedowns']:<3d} {e['falls']:<5d} {e['penalty_s']:<8.2f} {adj:<8}")


def summarize(runs):
    fin = [r for r in runs if r["student"]["status"] == "finish"]
    summary = {
        "opponents": list(PRACTICE_FIELD),
        "races": len(runs),
        "wins": sum(1 for r in fin if r["rank"] == 1),
        "finishes": len(fin),
        "points": int(sum(r["points"] for r in runs)),
        "max_points": POINTS[0] * len(runs),
        "mean_adjusted_time_s": float(np.mean([r["student"]["adjusted_time_s"] for r in fin])) if fin else None,
        "falls": int(sum(r["student"]["falls"] for r in runs)),
        "takedowns_caused": int(sum(r["student"]["takedowns"] for r in runs)),
        "per_lane": {},
        "runs": runs,
    }
    for lane in sorted({r["lane"] for r in runs}):
        lr = [r for r in runs if r["lane"] == lane]
        lf = [r for r in lr if r["student"]["status"] == "finish"]
        summary["per_lane"][str(lane)] = {
            "races": len(lr),
            "wins": sum(1 for r in lf if r["rank"] == 1),
            "points": int(sum(r["points"] for r in lr)),
            "mean_adjusted_time_s": float(np.mean([r["student"]["adjusted_time_s"] for r in lf])) if lf else None,
        }
    summary["win_rate"] = summary["wins"] / max(1, len(runs))
    return summary


def evaluate_policy(policy, seeds=(15, 17, 18), lanes=tuple(range(N_DUCKS)), algo="onnx", workers=1, low=None,
                    video_path=None, viz_dir=None, viz_label="Student vs practice field", verbose=True, **_):
    """Race `policy` (a callable, or a path to high.onnx or a submission folder) on every (seed, lane) pair.

    viz_dir: the visualizer folder. Every race is exported to viz_dir/runs/seed<S>_lane<L>/ and
    listed in viz_dir/runs/index.json (the viewer's race selector); the first race also goes to
    viz_dir/vienna/. video_path records the first race only.
    """
    pairs = [(int(s), int(l)) for s in seeds for l in lanes]
    first, rest = pairs[0], pairs[1:]
    if viz_dir:
        import shutil

        shutil.rmtree(Path(viz_dir) / "runs", ignore_errors=True)
    out = (lambda s, l: str(Path(viz_dir) / "runs" / run_id(s, l))) if viz_dir else (lambda s, l: None)
    low = resolve_low(policy, low)
    policy_fn = policy if callable(policy) else load_student_policy(algo, policy)
    runs = [race_once(policy_fn, *first, low=low, video_path=video_path, viz_dir=out(*first), label=viz_label)]
    if workers > 1 and rest and not callable(policy) and not callable(low):
        from multiprocessing import get_context

        with get_context("spawn").Pool(min(workers, len(rest))) as pool:
            low_arg = None if low is None else str(low)
            runs += pool.map(_worker, [(algo, str(policy), low_arg, s, l, out(s, l), viz_label) for s, l in rest])
    else:
        runs += [race_once(policy_fn, s, l, low=low, viz_dir=out(s, l), label=viz_label) for s, l in rest]
    if viz_dir:
        import shutil

        first_dir = Path(out(*first))
        (Path(viz_dir) / "vienna").mkdir(parents=True, exist_ok=True)
        for f in ("race-multi.bin", "race-multi.json"):
            shutil.copy(first_dir / f, Path(viz_dir) / "vienna" / f)
        write_run_index(viz_dir, [{"id": run_id(r["seed"], r["lane"]), "label": _practice_label(r)} for r in runs],
                        viz_label)
    summary = summarize(runs)
    if verbose:
        for run in runs:
            print_race(run)
        print(f"\nSummary: {summary['points']}/{summary['max_points']} points | {summary['wins']}/{len(runs)} wins | "
              f"{summary['finishes']}/{len(runs)} finishes | mean adjusted time {summary['mean_adjusted_time_s']}")
        for lane, s in summary["per_lane"].items():
            print(f"  lane {lane}: {s['points']} points, {s['wins']}/{s['races']} wins, mean adj {s['mean_adjusted_time_s']}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", default="high.onnx", help="high.onnx or a submission folder")
    parser.add_argument("--low", default=None, help="low-level policy: .onnx (default: the folder's low.onnx, or base_walker)")
    parser.add_argument("--algo", choices=["onnx", "baseline"], default="onnx")
    parser.add_argument("--seeds", type=int, nargs="+", default=[15, 17, 18])
    parser.add_argument("--lanes", type=int, nargs="+", default=list(range(N_DUCKS)))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-json", default="tournament_result.json")
    parser.add_argument("--video", default=None, help="record the first race to this .mp4")
    parser.add_argument("--viz", action="store_true", help="export every race for the 3D visualizer")
    parser.add_argument("--viz-dir", default="visualizer", help="the visualizer folder")
    args = parser.parse_args()

    algo = args.algo
    if algo != "baseline" and not Path(args.policy).exists():
        print(f"[notice] {args.policy} not found; evaluating the baseline (all-zero action) instead.")
        algo = "baseline"
    label = "Baseline (zero action) vs practice field" if algo == "baseline" else f"{Path(args.policy).name} vs practice field"
    policy = load_student_policy("baseline") if algo == "baseline" else args.policy
    summary = evaluate_policy(policy, seeds=args.seeds, lanes=args.lanes, algo=algo, workers=args.workers, low=args.low,
                              video_path=args.video, viz_dir=args.viz_dir if args.viz else None, viz_label=label)
    Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved evaluation report -> {args.out_json}")
    if args.viz:
        print(f"Exported {summary['races']} races for the 3D viewer -> {args.viz_dir}/runs/ (pick one in the 'Race' menu)")


if __name__ == "__main__":
    main()
