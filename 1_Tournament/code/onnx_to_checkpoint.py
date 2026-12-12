"""Turn an exported high.onnx back into a warm-start checkpoint for cleanrl_ppo.py --init-from.

    python code/onnx_to_checkpoint.py high_saved.onnx checkpoints_ours/high_saved.cleanrl_model
    python code/onnx_to_checkpoint.py high_saved.onnx checkpoints_ours/high_saved_s145.cleanrl_model 1,0.4,0.5

The optional third argument is the NEW action scale (CommandAction's `scale`). The output layer is rescaled
by old/new per action, so the network gives the same commands as before as long as it was not saturated
(|output| < new/old); only the range it can reach grows.

The .onnx holds the actor (actor_mean.*) and the observation statistics (mean, std), which is all a
warm start needs. The critic is not in the .onnx: it starts fresh (it relearns quickly). actor_logstd
is reset by cleanrl_ppo.py (--reset-logstd, the default).
"""
import sys

import numpy as np
import onnx
import onnx.numpy_helper as nh
import torch
from gymnasium.wrappers.utils import RunningMeanStd

src, dst = sys.argv[1], sys.argv[2]
w = {i.name: nh.to_array(i) for i in onnx.load(src).graph.initializer}
if len(sys.argv) > 3:
    new_scale = np.array([float(x) for x in sys.argv[3].split(",")], np.float32)
    ratio = w["scale"] / new_scale
    w["actor_mean.4.weight"] = w["actor_mean.4.weight"] * ratio[:, None]
    w["actor_mean.4.bias"] = w["actor_mean.4.bias"] * ratio
    print(f"rescaled the output layer: scale {w['scale']} -> {new_scale} (x {ratio})")
    w["scale"] = new_scale
hidden, obs_dim = w["actor_mean.0.weight"].shape
act_dim = w["actor_mean.4.weight"].shape[0]

torch.manual_seed(0)
critic = torch.nn.Sequential(torch.nn.Linear(obs_dim, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, hidden),
                             torch.nn.Tanh(), torch.nn.Linear(hidden, 1))
sd = {"actor_logstd": torch.zeros(1, act_dim)}
sd.update({f"critic.{k}": v.clone() for k, v in critic.state_dict().items()})
sd.update({k: torch.tensor(np.array(v)) for k, v in w.items() if k.startswith("actor_mean.")})
torch.save(sd, dst)

rms = RunningMeanStd(shape=(obs_dim,))
rms.mean = w["mean"].astype(np.float64)
rms.var = np.maximum(w["std"].astype(np.float64) ** 2 - 1e-8, 0.0)   # exact inverse of std = sqrt(var + 1e-8)
rms.count = 1e5      # treat the statistics as well established, so they drift only slowly
torch.save(rms, dst.replace(".cleanrl_model", ".obs_rms.pt"))
print(f"{src} -> {dst} (+ .obs_rms.pt): obs {obs_dim}, hidden {hidden}, act {act_dim}, scale {w.get('scale')}")
