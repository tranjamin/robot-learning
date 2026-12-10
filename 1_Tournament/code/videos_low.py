"""Film a low-level ONNX (61 -> 14, e.g. low.onnx / low_best.onnx) in every scenario -> videos_low/<name>.mp4.

    make train SCRIPT=code/videos_low.py ARGS="--policy low_best.onnx"

Each clip is one episode in WalkEnv (real time, 25 fps); the console prints whether the duck got up,
how long it took, its forward speed over the last 3 s and how often it fell.
"""
import argparse
import os

import imageio.v2 as imageio
import numpy as np
import onnxruntime as ort

from env_lowlevel import WalkEnv

SCENARIOS = [  # name, start, command (vx, vy, wz), terrain, seconds
    ("1_lying_getup_walk", "fallen", (0.3, 0.0, 0.0), "flat", 12.0),
    ("2_sitting_getup_walk", "sit", (0.3, 0.0, 0.0), "flat", 12.0),
    ("3_standing_walk_fast", "stand", (0.5, 0.0, 0.0), "flat", 10.0),
    ("4_standing_walk_turn", "stand", (0.3, 0.0, 0.8), "flat", 10.0),
    ("5_standing_still", "stand", (0.0, 0.0, 0.0), "flat", 8.0),
    ("6_course_lying_getup_walk", "fallen", (0.3, 0.0, 0.0), "vienna", 12.0),
]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="low_best.onnx")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="videos_low")
    a = p.parse_args()

    sess = ort.InferenceSession(a.policy, providers=["CPUExecutionProvider"])
    name_in = sess.get_inputs()[0].name
    policy = lambda o: sess.run(None, {name_in: o.astype(np.float32)[None]})[0].reshape(-1)
    os.makedirs(a.out, exist_ok=True)
    print(f"policy {a.policy}, seed {a.seed}")
    for name, start, cmd, terrain, secs in SCENARIOS:
        env = WalkEnv(terrain=terrain, fallen_start=0.0, sit_start=0.0, fixed_command=cmd, episode_s=secs,
                      render_mode="rgb_array")
        o, _ = env.reset(seed=a.seed, options={"start": start})
        frames, first_up, vx = [], None, []
        for t in range(int(secs / 0.02)):
            o, _, term, trunc, info = env.step(policy(o))
            vx.append(info["vel_body"][0])
            if first_up is None and not info["fallen"]:
                first_up = t * 0.02
            if t % 2 == 0:
                frames.append(env.render())
            if term or trunc:
                break
        env.close()
        path = f"{a.out}/{name}.mp4"
        imageio.mimsave(path, frames, fps=25)
        up = "never got up" if first_up is None else f"up after {first_up:.1f} s"
        print(f"{path}: cmd {cmd}, {up}, up at end {not info['fallen']}, "
              f"vx last 3 s {np.mean(vx[-150:]):+.2f} m/s, falls {info['falls']}", flush=True)
