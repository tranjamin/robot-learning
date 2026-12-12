"""Behaviour cloning of the hand-tuned lane follower (code/lane_controller.py) into the high-level network.

    python code/bc_collect.py      # -> checkpoints_ours/bc_data.npz (obs, teacher action / CommandAction scale)
    python code/bc_high.py         # -> checkpoints_ours/high_bc.cleanrl_model (+ .obs_rms.pt) and high_bc.onnx

The network has cleanrl_ppo.py's Agent layout (actor 16-64-64-3, tanh), so PPO can warm-start from it
(--init-from checkpoints_ours/high_bc.cleanrl_model). The critic stays fresh.
"""
import sys
import numpy as np
import torch
from gymnasium.wrappers.utils import RunningMeanStd

sys.path.insert(0, ".")
SCALE = np.array([1.0, 0.2, 0.4], np.float32)          # t1_envs.make_custom_highlevel_task's CommandAction scale
d = np.load("checkpoints_ours/bc_data.npz"); X, Y = d["X"].astype(np.float32), d["Y"].astype(np.float32)
rms = RunningMeanStd(shape=(16,)); rms.update(X.astype(np.float64)); rms.count = 1e5
Xn = np.clip((X - rms.mean) / np.sqrt(rms.var + 1e-8), -10, 10).astype(np.float32)

torch.manual_seed(0)
mk = lambda out: torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.Tanh(), torch.nn.Linear(64, 64), torch.nn.Tanh(),
                                     torch.nn.Linear(64, out))
actor, critic = mk(3), mk(1)
opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
xt, yt = torch.tensor(Xn), torch.tensor(Y)
idx = np.random.default_rng(0).permutation(len(X)); val, tr = idx[:1000], idx[1000:]
for ep in range(300):
    perm = np.random.permutation(tr)
    for i in range(0, len(perm), 256):
        b = perm[i:i + 256]
        loss = ((torch.clamp(actor(xt[b]), -1, 1) - yt[b]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    if ep % 50 == 0 or ep == 299:
        with torch.no_grad():
            v = ((torch.clamp(actor(xt[val]), -1, 1) - yt[val]) ** 2).mean().item()
        print(f"epoch {ep:3d} train {loss.item():.5f} val {v:.5f}")

sd = {"actor_logstd": torch.zeros(1, 3)}
sd.update({f"critic.{k}": v for k, v in critic.state_dict().items()})
sd.update({f"actor_mean.{k}": v for k, v in actor.state_dict().items()})
torch.save(sd, "checkpoints_ours/high_bc.cleanrl_model")
torch.save(rms, "checkpoints_ours/high_bc.obs_rms.pt")


class Deployed(torch.nn.Module):          # same as cleanrl_ppo.py's export: normalise -> actor -> clip -> scale
    def __init__(self):
        super().__init__()
        self.actor_mean = actor
        self.register_buffer("mean", torch.tensor(rms.mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(np.sqrt(rms.var + 1e-8), dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(SCALE))

    def forward(self, obs):
        return self.scale * torch.clamp(self.actor_mean(torch.clamp((obs - self.mean) / self.std, -10, 10)), -1, 1)


from export_submission import export_policy
export_policy(Deployed().eval(), "high_bc.onnx", obs_dim=16, act_dim=3)
print("saved checkpoints_ours/high_bc.cleanrl_model and high_bc.onnx")
