"""Collect (obs, teacher action) pairs: run the controller with noise (DAgger-style recovery states), label with the clean controller."""
import sys, numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "code")
from concurrent.futures import ProcessPoolExecutor
from lane_controller import make_controller
P = dict(vx=0.5, slow_turn=0.3, k_lat=1.8, k_yaw=2.5)
SCALE = np.array([1.0, 0.2, 0.4], np.float32)

def run(job):
    from env_tournament import ViennaTournamentEnv, PRACTICE_FIELD
    seed, lane, noise, field = job
    rng = np.random.default_rng(seed * 10 + lane)
    teacher = make_controller(**P)
    env = ViennaTournamentEnv(lane=lane, low_level="low.onnx", opponents=PRACTICE_FIELD if field else ("clean",) * 3)
    o, _ = env.reset(seed=seed); X, Y = [], []; done = False; held = None; hold = 0
    while not done:
        a = teacher(o); X.append(o.copy()); Y.append(np.clip(a / SCALE, -1, 1))
        if noise > 0 and hold <= 0 and rng.random() < 0.1:           # occasional 1-2 s perturbation
            held = np.array([rng.uniform(-0.3, 0.3), 0, rng.uniform(-0.4, 0.4)], np.float32); hold = rng.integers(5, 11)
        ex = a if hold <= 0 else held
        hold -= 1
        o, r, t, tr, info = env.step(ex); done = t or tr
    return np.array(X), np.array(Y), info["status"]

jobs = [(sd, ln, nz, fld) for sd in (101, 102, 103, 104, 105) for ln in range(4) for nz, fld in ((0, 0), (1, 1))]
with ProcessPoolExecutor(4) as ex:
    res = list(ex.map(run, jobs))
X = np.concatenate([r[0] for r in res]); Y = np.concatenate([r[1] for r in res])
np.savez("checkpoints_ours/bc_data.npz", X=X, Y=Y)
print("samples", len(X), "finished", sum(r[2] == "finish" for r in res), "/", len(res))
