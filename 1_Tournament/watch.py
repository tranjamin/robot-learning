"""Run a trained policy (.onnx) in a T1 task: print what it sees and does, optionally save a video.

384.195 Robot Learning, Tournament 1.

    python watch.py --env-id T1/LowStand-v0 --policy low_stand.onnx --video low_stand.mp4
    python watch.py --env-id T1/HighForward-v0 --policy high_forward.onnx --video high_forward.mp4
    python watch.py --env-id T1/HighForward-v0 --policy zero       # zero action = vx 0.5 m/s, for comparison
    python watch.py --env-id T1/LowStand-v0 --policy zero          # all-zero action, for comparison

The table shows a few named observations, the actions, the reward and the episode return.
"""
import argparse

import gymnasium as gym
import numpy as np

import t1_envs
from submission import load_onnx_policy

SHOW = {   # observations printed per task: (index, name)
    "T1/LowStand-v0": [(3, "gravity_x"), (4, "gravity_y"), (5, "gravity_z"), (0, "gyro_x"), (1, "gyro_y")],
    "T1/HighForward-v0": [(0, "target/0.5"), (1, "fwd_speed/0.5"), (2, "upright_z")],
    "T1/CustomHighLevel-v0": [(0, "placeholder")],
    "T1/CustomLowLevel-v0": [(3, "gravity_x"), (4, "gravity_y"), (5, "gravity_z"), (0, "gyro_x"), (1, "gyro_y")],
    "T1/LowWatch-v0": [(5, "gravity_z"), (48, "cmd_vx"), (50, "cmd_wz"), (0, "gyro_x"), (1, "gyro_y")],
}
SHOW_ACTIONS = {
    "T1/LowStand-v0": [2, 3, 4, 11, 12, 13], 
    "T1/HighForward-v0": [0, 1, 2],
    "T1/CustomHighLevel-v0": [0, 1, 2],
    "T1/CustomLowLevel-v0": [],
    "T1/LowWatch-v0": [2, 3, 11, 12],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env-id", default="T1/LowStand-v0")
    p.add_argument("--policy", default="zero", help=".onnx file, or 'zero' for the all-zero action")
    p.add_argument("--seed", type=int, default=1, help="seed of the printed (and filmed) episode")
    p.add_argument("--episodes", type=int, default=None, help="summary over this many more episodes (10 low, 4 high)")
    p.add_argument("--every", type=int, default=None, help="print every N steps (default: 0.5 s low, 2 s high)")
    p.add_argument("--video", default=None, help="save an .mp4 of the episode")
    args = p.parse_args()

    env = gym.make(args.env_id, render_mode="rgb_array" if args.video else None)
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    if args.policy == "zero":
        policy = lambda o: np.zeros(act_dim, np.float32)
    else:
        policy = load_onnx_policy(args.policy, obs_dim, act_dim, 12.0)
    low = "low" in args.env_id.lower()
    every = args.every or (25 if low else 5)
    dt = 0.02 if low else 0.2
    obs_names, act_names = t1_envs.NAMES[args.env_id]
    shown_obs = SHOW[args.env_id]
    shown_act = SHOW_ACTIONS[args.env_id]

    t1_envs.describe(args.env_id)
    header = " ".join(f"{n:>12}" for _, n in shown_obs) + " | " + " ".join(
        f"{act_names[j].split(' ')[0][:12]:>12}" for j in shown_act) + " | reward   return"
    print(f"{'t (s)':>6} " + header)
    obs, _ = env.reset(seed=args.seed)
    ret, t, done, frames = 0.0, 0, False, []
    while not done:
        # The exported .onnx already contains the action wrapper's scaling; the env applies it again,
        # so divide it back out here.
        a = np.asarray(policy(obs), np.float32) / env.get_wrapper_attr("deploy_scale")
        obs, r, term, trunc, info = env.step(a)
        ret += r
        t += 1
        done = term or trunc
        if args.video:
            frames.append(env.render()) if low and t % 2 == 0 else None
            if not low:
                frames.extend(env.unwrapped._last_subframes)
        if t % every == 0 or done:
            print(f"{t * dt:6.1f} " + " ".join(f"{obs[i]:+12.3f}" for i, _ in shown_obs) + " | "
                  + " ".join(f"{a[j]:+12.2f}" for j in shown_act) + f" | {r:+6.2f} {ret:8.1f}")
    reason = "terminated (fell)" if term and low else ("terminated" if term else "time limit")
    extra = ""
    print(f"episode: {t} steps ({t * dt:.1f} s), return {ret:.1f}, {reason}{extra}")
    env.close()

    n = args.episodes if args.episodes is not None else 10
    if n:
        lengths, extras = [], []
        for seed in range(100, 100 + n):
            env = gym.make(args.env_id)
            obs, _ = env.reset(seed=seed)
            done, k, err_sum = False, 0, 0.0
            while not done:
                obs, _, term, trunc, info = env.step(np.asarray(policy(obs), np.float32)
                                                     / env.get_wrapper_attr("deploy_scale"))
                k += 1
                err_sum += abs(info.get("speed", 0.0) - info.get("target", 0.0))
                done = term or trunc
            lengths.append(k)
            extras.append(err_sum / k if not low else 0.0)
            env.close()
        if low:
            print(f"summary over {n} more episodes: upright for the full 5 s in {sum(k == 250 for k in lengths)}/{n}, "
                  f"mean {np.mean(lengths) * dt:.1f} s")
        else:
            print(f"summary over {n} more episodes: mean |speed - target| {np.mean(extras):.3f} m/s")

    if args.video and frames:
        import imageio.v2 as imageio

        imageio.mimsave(args.video, frames, fps=25)
        print(f"Saved {args.video} ({len(frames)} frames, real time)")
    elif args.video:
        print(f"Unable to save video: no frames detected")

if __name__ == "__main__":
    main()
