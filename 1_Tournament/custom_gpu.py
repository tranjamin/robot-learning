"""GPU examples (NVIDIA GPU, image built with make build GPU=1): the same two small tasks as the CleanRL
examples, on thousands of environments at once.

384.195 Robot Learning, Tournament 1.

    python gpu_example.py --task low      # stand upright, from scratch          -> low_stand_gpu.onnx
    python gpu_example.py --task high     # walk forward at a target speed (drill) -> high_forward_gpu.pt

The low task runs on gpu_walk.GpuWalkEnv (one duck per environment); the high task is the forward-speed
drill of t1_envs.py (T1/HighForward-v0) with base_walker walking on the GPU. For the race itself use
gpu_race.GpuRaceEnv (4 ducks, lanes, penalties, practice ducks), as you would ViennaTournamentEnv. Both use gpu_ppo.py; your reward is
a function of the step's info (torch tensors, one row per environment). The physics is the same as on
the CPU, in float32: judge what you train with the CPU tools (watch.py, make evaluate) before you submit.
"""
import argparse
import math
import time

import common as common

import torch
import torch.nn as nn

print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))
print("Capability:", torch.cuda.get_device_capability(0))
print("Supported architectures:", torch.cuda.get_arch_list())

from export_submission import export_policy
from gpu_ppo import GpuPPOConfig, train_gpu_ppo

from torch.utils.tensorboard import SummaryWriter

class MLP(nn.Module):
    """obs -> action means; zero-initialised output (PPO squashes the samples to [-1, 1], squash=True)."""

    def __init__(self, n_in, n_out, hidden=(128, 128)):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.Tanh()]
            d = h
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs):
        return self.net(obs)


class Scale(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))

    def forward(self, x):
        return self.scale * x


class ActionScale:
    """The GPU counterpart of t1_envs' action wrappers: the policy acts in [-1, 1], the env gets scale * a."""

    def __init__(self, env, scale):
        self.env, self.scale = env, torch.as_tensor(scale, dtype=torch.float32, device=env.device)
        self.N, self.device, self.num_obs, self.num_actions = env.N, env.device, env.num_obs, env.num_actions

    def reset(self):
        return self.env.reset()

    def step(self, a):
        return self.env.step(self.scale * a)

def custom_low_level_task(args):
    from gpu_walk import GpuWalkEnv

    env = ActionScale(GpuWalkEnv(
        args.envs, 
        terrain=common.LowLevelDefaults.TERRAIN,
        fallen_start=common.LowLevelDefaults.FALLEN_START, 
        fixed_command=(0.0, 0.0, 0.0),
        episode_s=common.LowLevelDefaults.EPISODE_S
        ), common.LowLevelDefaults.SCALE)
    print("observation (61): gyro, gravity, joint_pos, joint_vel (0.02 s old), last_action, command, reserved")
    print("action (14): joint targets (rad) relative to the standing pose; here at most +-0.3 rad\n")

    def reward(obs, _, info, writer=None, global_step=0):                 # StandUprightReward of t1_envs.py, as tensors
        return common.low_level_reward(obs, info, writer=writer, writer_step=global_step)

    test = GpuWalkEnv(
        512, 
        terrain=common.LowLevelDefaults.TERRAIN, 
        fallen_start=common.LowLevelDefaults.FALLEN_START, 
        fixed_command=(0.0, 0.0, 0.0), 
        episode_s=common.LowLevelDefaults.EPISODE_S, 
        seed=9
        )

    def evaluate(policy):
        with torch.no_grad():
            o = test.reset()
            for _ in range(250):
                o, *_, info = test.step(0.3 * policy(o))
        up = ((info["upright_z"] < -0.9) & (info["height_m"] > 0.09)).float().mean().item()
        print(f"    eval: upright after 5 s in {up:.0%} of 512 ducks, falls/duck {info['falls'].float().mean():.2f}",
              flush=True)
        return up - 0.1 * info["falls"].float().mean().item()

    cfg = GpuPPOConfig(steps=args.steps or 30_000_000, rollout=24, lr=3e-4, critic_lr=1e-3, init_std=0.5,
                       squash=True, critic_warmup=0, eval_every=20)
    return env, MLP(61, 14), cfg, reward, evaluate, "low_gpu.onnx", (61, 14), 0.3

def custom_high_level_task(args):
    from gpu_race import GpuRaceEnv

    env = ActionScale(GpuRaceEnv(
        args.envs, 
        low_level=common.HighLevelDefaults.LOW_LEVEL,
        opponents=common.HighLevelDefaults.OPPONENTS,
        lane=common.HighLevelDefaults.LANE,
        max_race_s=common.HighLevelDefaults.EPISODE_TIMEOUT,
        seed=9
        ), common.LowLevelDefaults.SCALE)
    print("observation (<>): <>")
    print("action (<>): <>\n")

    def reward(obs, _, info, writer=None, global_step=0):                 # StandUprightReward of t1_envs.py, as tensors
        return common.high_level_reward(obs, info, writer=writer, writer_step=global_step)

    test = GpuRaceEnv(
        512, 
        low_level=common.HighLevelDefaults.LOW_LEVEL,
        opponents=common.HighLevelDefaults.OPPONENTS,
        lane=common.HighLevelDefaults.LANE,
        max_race_s=common.HighLevelDefaults.EPISODE_TIMEOUT,
        seed=9
        )

    def evaluate(policy):
        with torch.no_grad():
            o = test.reset()
            for _ in range(1000):
                o, *_, info = test.step(0.3 * policy(o))
        best_progress = (o["progress_m"]).mean().item()
        print(f"    eval: progress after 20s is {best_progress:.0%} of 512 ducks, falls/duck {info['falls'].float().mean():.2f}",
              flush=True)
        return best_progress - 0.1 * info["falls"].float().mean().item()
    
        # o, errs = test.reset(), []
        # with torch.no_grad():
        #     for _ in range(60):
        #         o, r, te, tr, info = test.step(torch.tensor(scale, device=test.device) * policy(o))
        #         errs.append(info["speed_error"].mean())
        # err = torch.stack(errs).mean().item()
        # print(f"    eval: mean |speed - target| {err:.3f} m/s (256 ducks, 12 s)", flush=True)
        # return -err

    cfg = GpuPPOConfig(steps=args.steps or 1_000_000, rollout=16, lr=3e-4, critic_lr=1e-3, init_std=0.5,
                       squash=True, critic_warmup=0, eval_every=10)
    return env, MLP(16, 3, hidden=(64, 64)), cfg, reward, evaluate, "high_gpu.onnx", (16), (1.0, 0.3, 0.3)

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["low", "high"], default="low")
    p.add_argument("--envs", type=int, default=None, help="parallel environments (default: 4096 low, 1024 high)")
    p.add_argument("--steps", type=int, default=None)
    args = p.parse_args()
    args.envs = args.envs or (4096 if args.task == "low" else 2048)
    
    run_name = f"GPU__{args.task}__{int(time.time())}"  # T1
    
    env, actor, cfg, reward, evaluate, out, dims, scale = (custom_low_level_task if args.task == "low" else custom_high_level_task)(args)
    cfg.run_name = run_name
    t = time.time()
    best, _ = train_gpu_ppo(env, actor, cfg, reward_fn=reward, evaluate=evaluate)
    print(f"trained {cfg.steps:,} steps in {(time.time() - t) / 60:.1f} min")
    policy = nn.Sequential(best, Scale(scale)).cpu().eval()
    if out.endswith(".onnx"):
        export_policy(policy, out, obs_dim=dims[0], act_dim=dims[1])
    else:                                     # the drill policy has 3 inputs: it is not a race policy
        torch.save(policy.state_dict(), out)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
