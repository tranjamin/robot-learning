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

from common import Args
import tyro
import t1_envs
import onnx2torch

print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))
print("Capability:", torch.cuda.get_device_capability(0))
print("Supported architectures:", torch.cuda.get_arch_list())

from export_submission import export_policy
from gpu_ppo import GpuPPOConfig, train_gpu_ppo
import numpy as np
from env_tournament import as_low_level

from torch.utils.tensorboard import SummaryWriter

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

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

class ActorMLP(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.net = nn.Sequential(
            layer_init(nn.Linear(np.array(n_in).prod(), 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, np.prod(n_out)), std=0.01),
        )
        
    def forward(self, x):
        return self.net(x)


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

def low_task(args):
    from gpu_walk import GpuWalkEnv

    env = ActionScale(GpuWalkEnv(args.envs, terrain="flat", fallen_start=0.0, fixed_command=(0.0, 0.0, 0.0),
                                 episode_s=5.0), 0.3)
    print("observation (61): gyro, gravity, joint_pos, joint_vel (0.02 s old), last_action, command, reserved")
    print("action (14): joint targets (rad) relative to the standing pose; here at most +-0.3 rad\n")

    def reward(obs, _, info):                 # StandUprightReward of t1_envs.py, as tensors
        up = -info["upright_z"]
        return 1.0 + up + 5.0 * info["height_m"].clamp(max=0.11) - 5.0 * info["new_fall"].float()

    test = GpuWalkEnv(512, terrain="flat", fallen_start=0.0, fixed_command=(0.0, 0.0, 0.0), episode_s=100, seed=9)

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
    return env, MLP(61, 14), cfg, reward, evaluate, "low_stand_gpu.onnx", (61, 14), 0.3


class GpuSpeedDrill:
    """T1/HighForward-v0 on the GPU: the race's 3-number action -> walking command, base_walker walking 10
    control steps (0.2 s) per decision on flat ground. Observation: target speed / 0.5, measured forward
    speed / 0.5, upright_z. Target 0.1-0.4 m/s, new every 3 s; 12 s episodes."""

    def __init__(self, n, seed=0):
        from gpu_walk import GpuWalkEnv
        from walker_net import WalkerMLP

        self.walk = GpuWalkEnv(n, terrain="flat", fallen_start=0.0, fixed_command=(0.0, 0.0, 0.0), episode_s=1e6,
                               seed=seed)
        self.low = WalkerMLP.from_onnx("checkpoints/base_walker.onnx").to(self.walk.device).eval()
        self.N, self.device, self.num_obs, self.num_actions = n, self.walk.device, 3, 3
        self.targets = torch.tensor([0.1, 0.2, 0.3, 0.4], device=self.device)
        self.gen = torch.Generator(device=self.device).manual_seed(seed + 1)

    def _new_targets(self, mask):
        k = torch.randint(0, 4, (int(mask.sum()),), device=self.device, generator=self.gen)
        self.target[mask] = self.targets[k]

    def _obs(self):
        return torch.stack([self.target / 0.5, self.speed / 0.5, self.upright], -1)

    def reset(self):
        self.obs61 = self.walk.reset()
        self.t = torch.randint(0, 60, (self.N,), device=self.device, generator=self.gen)   # staggered episodes
        self.target = torch.zeros(self.N, device=self.device)
        self._new_targets(torch.ones(self.N, dtype=torch.bool, device=self.device))
        self.speed = torch.zeros(self.N, device=self.device)
        self.upright = -torch.ones(self.N, device=self.device)
        return self._obs()

    def step(self, a):
        a = a.clamp(-1, 1)
        cmd = torch.stack([0.5 + a[:, 0], 0.5 * a[:, 1], 2.5 * a[:, 2]], -1)      # the race's mapping
        speed, fell = torch.zeros(self.N, device=self.device), torch.zeros(self.N, dtype=torch.bool, device=self.device)
        for _ in range(10):
            self.walk.command = cmd
            self.obs61[:, 48:51] = cmd
            with torch.no_grad():
                self.obs61, _, _, _, info = self.walk.step(self.low(self.obs61))
            speed += info["vel_body"][:, 0] / 10
            fell |= info["new_fall"]
        target = self.target.clone()
        self.speed, self.upright = speed, info["upright_z"]
        reward = -4.0 * (speed - target).abs() - 2.0 * info["fallen"].float()
        self.t += 1
        self._new_targets(self.t % 15 == 0)
        trunc = self.t >= 60
        term = torch.zeros_like(trunc)
        info = {"speed_error": (speed - target).abs(), "fell": fell}
        if trunc.any():
            info["final_obs"] = self._obs()
            # a new episode: fresh start states for these ducks, new targets
            self.walk._reset_envs(trunc)
            self.obs61 = self.walk._obs()
            self.t[trunc] = 0
            self._new_targets(trunc)
        return self._obs(), reward, term, trunc, info


def high_task(args):
    scale = (1.0, 0.3, 0.3)
    env = ActionScale(GpuSpeedDrill(args.envs), scale)
    print("drill observation (3): target_speed / 0.5, measured_speed / 0.5, upright_z")
    print("action (3) in [-1, 1]: vx = 0.5 + 1.0 a0, vy = 0.5 a1, wz = 2.5 a2 (narrowed here: a1, a2 x 0.3)\n")
    test = GpuSpeedDrill(256, seed=9)

    def evaluate(policy):
        o, errs = test.reset(), []
        with torch.no_grad():
            for _ in range(60):
                o, r, te, tr, info = test.step(torch.tensor(scale, device=test.device) * policy(o))
                errs.append(info["speed_error"].mean())
        err = torch.stack(errs).mean().item()
        print(f"    eval: mean |speed - target| {err:.3f} m/s (256 ducks, 12 s)", flush=True)
        return -err

    cfg = GpuPPOConfig(steps=args.steps or 1_000_000, rollout=16, lr=3e-4, critic_lr=1e-3, init_std=0.5,
                       squash=True, critic_warmup=0, eval_every=10)
    return env, MLP(3, 3), cfg, None, evaluate, "high_forward_gpu.pt", (3, 3), scale


def custom_low_level_task(args: Args):
    from gpu_walk import GpuWalkEnv

    env = ActionScale(GpuWalkEnv(
        args.num_envs, 
        terrain=common.LowLevelDefaults.TERRAIN,
        fallen_start=common.LowLevelDefaults.FALLEN_START, 
        fixed_command=(0.0, 0.0, 0.0),
        episode_s=common.LowLevelDefaults.EPISODE_S
        ), common.LowLevelDefaults.SCALE)

    def reward(obs, _, info, writer=None, global_step=0, prev_obs=None, prev_info=None, has_reset=None):                 # StandUprightReward of t1_envs.py, as tensors
        return common.low_level_reward(obs, info, writer=writer, writer_step=global_step, prev_obs=prev_obs, prev_info=prev_info, has_reset=has_reset)

    test = GpuWalkEnv(
        args.num_envs // 4, 
        terrain=common.LowLevelDefaults.TERRAIN, 
        fallen_start=common.LowLevelDefaults.FALLEN_START, 
        fixed_command=(0.0, 0.0, 0.0), 
        episode_s=common.LowLevelDefaults.EPISODE_S, 
        seed=9
        )

    def evaluate(policy):
        print("starting evaluation...")
        t0 = time.time()
        with torch.no_grad():
            o = test.reset()
            for _ in range(250):
                o, *_, info = test.step(torch.as_tensor(common.LowLevelDefaults.SCALE, device=test.device) * policy(o))
        up = ((info["upright_z"] < -0.9) & (info["height_m"] > 0.09)).float().mean().item()
        print(f"    eval after {(time.time() - t0):.3}s on {args.num_envs // 4} ducks: upright after 5s in {up:.0%}, falls/duck {info['falls'].float().mean():.2f}",
              flush=True)
        return up - 0.1 * info["falls"].float().mean().item()
    
    cfg = GpuPPOConfig(
        steps=args.total_timesteps,
        rollout=args.num_steps,
        lr = args.learning_rate,
        critic_lr=1e-3,
        init_std=0.5,
        squash=True,
        eval_every=20,
        critic_warmup=0,
        target_kl=args.target_kl,
        seed=args.seed,
        lam=args.gae_lambda,
        gamma=args.gamma,
        clip=args.clip_coef,
        epochs=args.update_epochs,
        minibatches=args.num_minibatches,
        warm_start=args.warm_start,
        num_envs=args.num_envs,
        env_params={
            "terrain": common.LowLevelDefaults.TERRAIN,
            "fallen_start": common.LowLevelDefaults.FALLEN_START,
            "fixed_command": (0.0, 0.0, 0.0),
            "episode_s": common.LowLevelDefaults.EPISODE_S,
            "scale": common.LowLevelDefaults.SCALE
        }
    )
    
    return env, ActorMLP(61, 14), cfg, reward, evaluate, "low_gpu.onnx", (61, 14), common.LowLevelDefaults.SCALE

def custom_high_level_task(args: Args):
    from gpu_race import GpuRaceEnv
    from walker_net import WalkerMLP
    from pathlib import Path
    
    HERE = Path(__file__).resolve().parent
    if common.HighLevelDefaults.LOW_LEVEL is None:
        low_level = WalkerMLP.from_onnx(HERE / "checkpoints" / "base_walker.onnx")
    else:
        try:
            low_level = WalkerMLP.from_onnx(HERE / common.HighLevelDefaults.LOW_LEVEL)
        except ValueError:
            low_level = onnx2torch.convert(HERE / common.HighLevelDefaults.LOW_LEVEL)
            # low_level = as_low_level(HERE / common.HighLevelDefaults.LOW_LEVEL)
            # low_level = low_level.act if hasattr(low_level, "act") else low_level
            
    
    env = ActionScale(GpuRaceEnv(
        args.num_envs, 
        low_level=low_level,
        opponents=common.HighLevelDefaults.OPPONENTS,
        lane=common.HighLevelDefaults.LANE,
        max_race_s=common.HighLevelDefaults.EPISODE_TIMEOUT,
        seed=9
        ), common.HighLevelDefaults.SCALE)

    def reward(obs, _, info, writer=None, global_step=0, prev_obs=None, prev_info=None, has_reset=None):                 # StandUprightReward of t1_envs.py, as tensors
        return common.high_level_reward(obs, info, writer=writer, writer_step=global_step, prev_obs=prev_obs, prev_info=prev_info, has_reset=has_reset)

    test = GpuRaceEnv(
        args.num_envs // 4, 
        low_level=low_level,
        opponents=common.HighLevelDefaults.OPPONENTS,
        lane=common.HighLevelDefaults.LANE,
        max_race_s=common.HighLevelDefaults.EPISODE_TIMEOUT,
        seed=9
        )

    def evaluate(policy):
        print("start evaluation...")
        t0 = time.time()
        with torch.no_grad():
            o = test.reset()
            for _ in range(args.num_steps):
                o, *_, info = test.step(torch.as_tensor(common.HighLevelDefaults.SCALE, device=test.device) * policy(o))
        best_progress = (o[:, common.HighLevelObs.PROGRESS_REM.value]).mean().item()
        print(f"    eval after {(time.time() - t0):.3}s on {args.num_envs // 4} ducks: average progress after 60 steps is {best_progress:.0%}, falls/duck {info['falls'].float().mean():.2f}",
              flush=True)
        return best_progress - 0.1 * info["falls"].float().mean().item()
    
    cfg = GpuPPOConfig(
        steps=args.total_timesteps,
        rollout=args.num_steps,
        lr = args.learning_rate,
        critic_lr=1e-3,
        init_std=0.5,
        squash=True,
        eval_every=10,
        critic_warmup=0,
        target_kl=args.target_kl,
        seed=args.seed,
        lam=args.gae_lambda,
        gamma=args.gamma,
        clip=args.clip_coef,
        epochs=args.update_epochs,
        minibatches=args.num_minibatches,
        warm_start=args.warm_start,        
        num_envs=args.num_envs,
        env_params={
            "low_level": common.HighLevelDefaults.LOW_LEVEL,
            "opponents": common.HighLevelDefaults.OPPONENTS,
            "lane": common.HighLevelDefaults.LANE,
            "max_race_s": common.HighLevelDefaults.EPISODE_TIMEOUT,
            "seed": 9,
            "scale": common.HighLevelDefaults.SCALE
        }
    )
    
    return env, ActorMLP(16, 3), cfg, reward, evaluate, "high_gpu.onnx", (16, 3), common.HighLevelDefaults.SCALE

def main():
    args = tyro.cli(Args)
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size
    run_name = f"GPU_{args.env_id.replace('/', '_')}__{args.exp_name}__{args.seed}__{int(time.time())}"  # T1
    t1_envs.describe(args.env_id)  # T1: print the observation and action names
        
    match args.env_id:
        case "T1/CustomLowLevel-v0":
            task_fn = custom_low_level_task
        case "T1/CustomHighLevel-v0":
            task_fn = custom_high_level_task
        case "T1/LowStand-v0":
            task_fn = low_task
        case "T1/HighForward-v0":
            task_fn = high_task
        case _:
            raise NotImplementedError("Environment not implemented in GPU")
    
    env, actor, cfg, reward, evaluate, out, dims, scale = task_fn(args)
    
    cfg.run_name = run_name
    t = time.time()
    best, _ = train_gpu_ppo(env, actor, cfg, reward_fn=reward, evaluate=evaluate)
    print(f"trained {cfg.steps:,} steps in {(time.time() - t) / 60:.1f} min")
    policy = nn.Sequential(best, Scale(scale)).cpu().eval()
    
    if args.onnx_out:
        export_policy(policy, out, obs_dim=dims[0], act_dim=dims[1])
        export_policy(policy, f"runs/{run_name}/out.onnx", obs_dim=dims[0], act_dim=dims[1])
    
    torch.save(policy.state_dict(), f"runs/{run_name}/policy.model")
    
    # if out.endswith(".onnx"):
        # export_policy(policy, out, obs_dim=dims[0], act_dim=dims[1])
    # else:                                     # the drill policy has 3 inputs: it is not a race policy
        # torch.save(policy.state_dict(), out)
        # print(f"Saved {out}")


if __name__ == "__main__":
    main()
