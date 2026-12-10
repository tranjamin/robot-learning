"""Score a low-level ONNX in WalkEnv: get-up rate/time from sitting and fallen starts, standing, walking speed.

    make train SCRIPT=code/eval_low.py ARGS="--policy low.onnx --terrain flat --seeds 10"
(`make train` just runs `python <SCRIPT> <ARGS>` in Docker, so it works for evaluation too.)
"""
import argparse

import numpy as np
import onnxruntime as ort

from env_lowlevel import WalkEnv


def load(path):
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name
    return lambda o: s.run(None, {name: o.astype(np.float32)[None]})[0].reshape(-1)


def run(pol, start, cmd, secs, seeds, terrain):
    rows = []
    for seed in range(seeds):
        env = WalkEnv(terrain=terrain, fallen_start=0.0, sit_start=0.0, fixed_command=cmd, episode_s=secs)
        o, _ = env.reset(seed=seed, options={"start": start})
        first_up, up, vx = None, [], []
        for t in range(int(secs / 0.02)):
            o, _, term, trunc, info = env.step(pol(o))
            up.append(not info["fallen"])
            vx.append(info["vel_body"][0])
            if first_up is None and not info["fallen"]:
                first_up = t * 0.02
            if term or trunc:
                break
        rows.append((first_up, float(np.mean(up[-100:])), float(np.mean(vx[-250:])), info["falls"]))
    got = [r[0] for r in rows if r[0] is not None]
    print(f"  {start:6s} cmd={cmd}: got up {len(got)}/{seeds}" + (f" (mean {np.mean(got):.1f}s)" if got else "")
          + f" | standing last 2s {np.mean([r[1] for r in rows]):.2f} | vx {np.mean([r[2] for r in rows]):+.2f} m/s"
          + f" | new falls {np.mean([r[3] for r in rows]):.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="low.onnx")
    p.add_argument("--terrain", default="flat")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--secs", type=float, default=10.0)
    a = p.parse_args()
    pol = load(a.policy)
    print(a.policy, a.terrain)
    for start in ("sit", "fallen", "stand"):
        run(pol, start, (0.0, 0.0, 0.0), a.secs, a.seeds, a.terrain)
    for cmd in ((0.3, 0.0, 0.0), (0.5, 0.0, 0.0), (0.3, 0.0, 0.8)):
        run(pol, "stand", cmd, a.secs, a.seeds, a.terrain)
    run(pol, "fallen", (0.3, 0.0, 0.0), a.secs, a.seeds, a.terrain)
