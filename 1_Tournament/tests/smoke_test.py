"""Install check, run by `docker build` (about 15 s): if this passes, the image works.

384.195 Robot Learning, Tournament 1.

Physics, both training environments, headless rendering, CleanRL PPO, the PyTorch copy
of the shipped gait, ONNX export of both policies and the submission check. The
full test suite (tests/test_tournament.py) is run by the course staff.
"""
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def step(msg):
    print(f"[smoke] {msg}", flush=True)


def main():
    t0 = time.time()
    import torch
    from check_submission import run_checks
    from env_lowlevel import WalkEnv
    from env_tournament import ViennaRace, ViennaTournamentEnv
    from export_submission import export_policy, write_team
    import gymnasium as gym
    import t1_envs
    from cleanrl_ppo import Agent
    from walker_net import WalkerMLP, check_copy

    env = ViennaTournamentEnv(lane="random", render_mode="rgb_array")
    obs, info = env.reset(seed=15)
    assert obs.shape == (16,) and np.all(np.isfinite(obs))
    for _ in range(10):
        obs, rew, term, trunc, info = env.step(np.array([0.2, 0.0, 0.0], np.float32))
        assert np.all(np.isfinite(obs)) and np.isfinite(rew)
    img = env.render()
    assert img.shape == (432, 640, 3) and img.std() > 5, "headless rendering produced a blank image"
    env.close()
    step(f"high-level race env, physics and EGL rendering ok (lane {info['lane']})")

    walk = WalkEnv(fallen_start=0.0)
    o, _ = walk.reset(seed=0)
    assert o.shape == (61,)
    for start in ("sit", "fallen"):
        walk.reset(seed=1, options={"start": start})
    for _ in range(10):
        o, r, te, tr, info = walk.step(np.zeros(14, np.float32))
    walk.close()
    step("low-level walk env ok")

    for env_id in ("T1/LowStand-v0", "T1/HighForward-v0"):
        v = gym.vector.SyncVectorEnv([lambda: gym.make(env_id)])
        o, _ = v.reset(seed=0)
        a, *_ = Agent(v).get_action_and_value(torch.as_tensor(o, dtype=torch.float32))
        v.step(a.numpy())
        v.close()
    err = check_copy(ROOT / "checkpoints" / "base_walker.onnx")
    step(f"CleanRL PPO on T1/LowStand-v0 + T1/HighForward-v0, walker copy ok (torch {torch.__version__}, "
         f"copy error {err:.1e})")

    with tempfile.TemporaryDirectory() as td:
        high = torch.nn.Sequential(torch.nn.Linear(16, 3), torch.nn.Tanh())
        export_policy(high, Path(td) / "high.onnx", obs_dim=16, act_dim=3)
        export_policy(WalkerMLP.from_onnx(ROOT / "checkpoints" / "base_walker.onnx"), Path(td) / "low.onnx",
                      obs_dim=61, act_dim=14)
        write_team(td, "G00", "Smoke Test", ["Build"], "none")
        report = run_checks(td, smoke_race=False, verbose=False)
        assert report["ok"], report["errors"]
        race = ViennaRace(["learner", "clean", "bad3", "bad4"])
        race.reset(1)
        for _ in range(50):
            race.substep()
        assert not race.unstable
    step("ONNX export of both policies, submission check and referee engine ok")
    step(f"PASSED in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
