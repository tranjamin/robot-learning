"""Launch the 3D Vienna 4-Duck Web Visualizer for Tournament 1.

384.195 Robot Learning, Tournament 1.

Usage:
    python visualize.py --policy high.onnx --low low.onnx --seed 15 --lane 2 --port 8080
    python visualize.py --policy submission --port 8080
    python visualize.py --serve-only --port 8080
    python visualize.py --heats scrimmage_results    # every heat of a referee run, with a race menu
"""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from evaluate_tournament import evaluate_policy, load_student_policy, write_run_index


def import_heats(results_dir, viz_root):
    """Copy the replays of a referee run (referee.py final --replays) into visualizer/runs/ with a race menu."""
    import json
    import shutil

    results_dir = Path(results_dir)
    result = json.loads((results_dir / "final_results.json").read_text())
    runs_dir = Path(viz_root) / "runs"
    shutil.rmtree(runs_dir, ignore_errors=True)
    items = []
    for h in result["heats"] + [h for rnd in result["tiebreak_rounds"] for h in rnd]:
        src = results_dir / "replays" / f"heat_{h['heat']:03d}"
        if not (src / "race-multi.json").exists():
            continue
        shutil.copytree(src, runs_dir / f"heat_{h['heat']:03d}")
        order = sorted(h["entries"], key=lambda e: e["position"])
        podium = ", ".join(f"{e['position']}. {e['entrant']}" for e in order)
        items.append({"id": f"heat_{h['heat']:03d}",
                      "label": f"Heat {h['heat']} · seed {h['seed_used']} · rot {h['rotation']} · {podium}"})
    if not items:
        raise SystemExit(f"no replays in {results_dir}/replays; run referee.py final ... --replays")
    tag = "OFFICIAL" if result.get("official") else "Scrimmage"
    write_run_index(viz_root, items, f"{tag}: {len(items)} heats")
    return len(items)


class _QuietHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        super().end_headers()

    def log_message(self, format, *args):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", "--ckpt", dest="ckpt", default="high.onnx", help="high.onnx or a submission folder")
    parser.add_argument("--algo", choices=["onnx", "baseline"], default="onnx")
    parser.add_argument("--seed", type=int, default=15)
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--low", default=None, help="low-level policy .onnx (default: base_walker)")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--viz-root", default=None, help="serve this copy of the visualizer folder instead")
    parser.add_argument("--heats", default=None, help="referee results folder: show all its heats")
    parser.add_argument("--serve-only", action="store_true", help="Serve existing visualizer/vienna/race-multi.{bin,json} without re-running simulation.")
    args = parser.parse_args()

    viz_root = Path(args.viz_root) if args.viz_root else Path(__file__).resolve().parent / "visualizer"
    viz_data = viz_root / "vienna"

    if args.heats:
        print(f"[Visualizer] loaded {import_heats(args.heats, viz_root)} heats from {args.heats}")
    elif not args.serve_only or not (viz_data / "race-multi.bin").exists():
        ckpt_path = Path(args.ckpt)
        if args.algo == "baseline" or not ckpt_path.exists():
            if args.algo != "baseline":
                print(f"[Visualizer] {ckpt_path} not found; recording the baseline (zero action) vs the practice field...")
            pol = load_student_policy("baseline")
            label = "Baseline (zero action) vs practice field"
        else:
            pol = load_student_policy("onnx", ckpt_path)
            label = f"{ckpt_path.name} vs practice field"
        evaluate_policy(pol, seeds=(args.seed,), lanes=(args.lane,), low=args.low, viz_dir=viz_root, viz_label=label)

    handler = partial(_QuietHandler, directory=str(viz_root))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"\n============================================================")
    print(f"  3D Vienna 4-Duck Visualizer ready!")
    print(f"  Open in browser: http://localhost:{args.port}/vienna.html")
    if (viz_root / "runs" / "index.json").exists():
        print(f"  Pick a race (seed / lane / heat) in the 'Race' menu at the top.")
    print(f"  Press Ctrl+C to stop.")
    print(f"============================================================\n", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nVisualizer stopped.")
        server.server_close()


if __name__ == "__main__":
    main()
