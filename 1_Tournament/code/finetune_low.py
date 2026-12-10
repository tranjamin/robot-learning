"""Low level: PPO fine-tuning of the shipped gait (checkpoints/base_walker.onnx) -> low.onnx.

Why: base_walker already stands and walks on command but cannot get up. Learning to walk from scratch
needs far more compute than we have, and fine-tuning it is allowed (rule R1). This script keeps its
network (walker_net.WalkerMLP, observation normaliser inside) as the policy mean and trains it with PPO
on WalkEnv with RANDOM walking commands and a mix of standing / sitting / fallen starts, so the one
network learns to get up AND keep following commands.

Run (from the repo root, inside Docker):
    make train SCRIPT=code/finetune_low.py ARGS="--total-timesteps 3000000 --onnx-out low.onnx"
Later stages (warm start from the previous checkpoint, harder mix, race terrain):
    make train SCRIPT=code/finetune_low.py ARGS="--init-from runs/<run>/policy.pt --terrain vienna \
        --fallen-start 0.4 --total-timesteps 3000000 --onnx-out low_v2.onnx"

Reward = WalkEnv's own default reward (velocity tracking when up; height x uprightness when down;
-5 per new fall; small action-rate cost), plus optional extra terms (see EXTRA_* below).
The action is the raw joint-target offset in rad (the env clips to +-12), exactly as in the race:
nothing is rescaled, so the exported network is the trained network.
"""
import os
import random
import time
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.distributions.normal import Normal
from torch.utils.tensorboard import SummaryWriter

from env_lowlevel import WalkEnv
from walker_net import WalkerMLP

LOW_LIMIT = 12.0


@dataclass
class Args:
    exp_name: str = "finetune_low"
    seed: int = 1
    onnx_out: str = "low.onnx"
    """write the deterministic policy here at the end"""
    base: str = "checkpoints/base_walker.onnx"
    """gait to start from (ignored with --init-from)"""
    init_from: str = None
    """policy.pt of an earlier run to continue from"""

    # task
    terrain: str = "flat"
    """'flat' first, then 'vienna' (washboard, hills, corners)"""
    fallen_start: float = 0.3
    """probability of starting lying on the ground in a random pose"""
    sit_start: float = 0.35
    """probability of starting sitting (checked after fallen_start)"""
    episode_s: float = 10.0
    """episode length in seconds"""

    # PPO
    total_timesteps: int = 3_000_000
    num_envs: int = 8
    num_steps: int = 256
    learning_rate: float = 1e-4
    """small: we fine-tune a working gait, not train from scratch"""
    anneal_lr: bool = True
    gamma: float = 0.995
    """50 Hz control: 0.995 is a ~4 s horizon (getting up takes a while)"""
    gae_lambda: float = 0.95
    num_minibatches: int = 8
    update_epochs: int = 5
    clip_coef: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    init_std: float = 0.2
    """initial exploration noise on the joint targets (rad)"""
    min_std: float = 0.03
    critic_warmup_iters: int = 10
    """iterations that train only the value function, so a random critic cannot wreck the gait"""
    save_every: int = 25


def make_env(args: Args):
    def thunk():
        env = WalkEnv(terrain=args.terrain, fallen_start=args.fallen_start, sit_start=args.sit_start,
                      episode_s=args.episode_s)           # fixed_command=None: random commands
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = gym.wrappers.NormalizeReward(env, gamma=args.gamma)
        env = gym.wrappers.TransformReward(env, lambda r: float(np.clip(r, -10, 10)))
        return env

    return thunk


class Agent(nn.Module):
    def __init__(self, base, init_std):
        super().__init__()
        self.actor = WalkerMLP.from_onnx(base) if base else WalkerMLP()        # obs (B,61) -> joint targets (rad)
        self.register_buffer("c_mean", self.actor.obs_mean.clone())
        self.register_buffer("c_std", self.actor.obs_std.clone().clamp(min=1e-2))
        self.critic = nn.Sequential(nn.Linear(61, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 1))
        self.logstd = nn.Parameter(torch.full((1, 14), float(np.log(init_std))))

    def value(self, obs):
        return self.critic(torch.clamp((obs - self.c_mean) / self.c_std, -10, 10))

    def dist(self, obs):
        mean = self.actor(obs)
        return Normal(mean, self.logstd.exp().expand_as(mean))

    def act(self, obs, action=None):
        d = self.dist(obs)
        if action is None:
            action = d.sample()
        return action, d.log_prob(action).sum(1), d.entropy().sum(1), self.value(obs).flatten()


class Deployed(nn.Module):
    """What the referee runs: the trained mean network, clipped to the env's joint-target range."""

    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, obs):
        return torch.clamp(self.actor(obs), -LOW_LIMIT, LOW_LIMIT)


def save(agent, path, args):
    torch.save({"agent": agent.state_dict(), "args": vars(args)}, path)


if __name__ == "__main__":
    args = tyro.cli(Args)
    batch = args.num_envs * args.num_steps
    minibatch = batch // args.num_minibatches
    iters = args.total_timesteps // batch
    run_name = f"lowlevel__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = f"runs/{run_name}"
    writer = SummaryWriter(run_dir)
    writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    envs = gym.vector.AsyncVectorEnv([make_env(args) for _ in range(args.num_envs)],
                                     autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    agent = Agent(None if args.init_from else args.base, args.init_std)
    if args.init_from:
        agent.load_state_dict(torch.load(args.init_from, map_location="cpu")["agent"])
        print(f"warm start from {args.init_from}")
    opt = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    obs = torch.zeros(args.num_steps, args.num_envs, 61)
    actions = torch.zeros(args.num_steps, args.num_envs, 14)
    logprobs = torch.zeros(args.num_steps, args.num_envs)
    rewards = torch.zeros(args.num_steps, args.num_envs)
    dones = torch.zeros(args.num_steps, args.num_envs)
    values = torch.zeros(args.num_steps, args.num_envs)

    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.as_tensor(next_obs, dtype=torch.float32)
    next_done = torch.zeros(args.num_envs)
    global_step, t0 = 0, time.time()

    for it in range(1, iters + 1):
        warmup = it <= args.critic_warmup_iters
        if args.anneal_lr:
            opt.param_groups[0]["lr"] = (1.0 - (it - 1.0) / iters) * args.learning_rate
        ep_returns, upright_frac = [], []
        for t in range(args.num_steps):
            global_step += args.num_envs
            obs[t], dones[t] = next_obs, next_done
            with torch.no_grad():
                a, lp, _, v = agent.act(next_obs)
            actions[t], logprobs[t], values[t] = a, lp, v
            o, r, term, trunc, infos = envs.step(a.numpy())
            next_done = torch.as_tensor(np.logical_or(term, trunc), dtype=torch.float32)
            rewards[t] = torch.as_tensor(r, dtype=torch.float32)
            next_obs = torch.as_tensor(o, dtype=torch.float32)
            upright_frac.append(float((next_obs[:, 5] < -0.8).float().mean()))     # gravity_z ~ -1 when upright
            fi = infos.get("final_info")
            if fi is not None and "episode" in fi:
                for i in np.flatnonzero(fi["_episode"]):
                    ep_returns.append(float(fi["episode"]["r"][i]))
                    writer.add_scalar("charts/episodic_return", fi["episode"]["r"][i], global_step)

        with torch.no_grad():
            next_value = agent.value(next_obs).flatten()
            adv = torch.zeros_like(rewards)
            last = 0
            for t in reversed(range(args.num_steps)):
                nonterm = 1.0 - (next_done if t == args.num_steps - 1 else dones[t + 1])
                nv = next_value if t == args.num_steps - 1 else values[t + 1]
                delta = rewards[t] + args.gamma * nv * nonterm - values[t]
                adv[t] = last = delta + args.gamma * args.gae_lambda * nonterm * last
            ret = adv + values

        b_obs, b_act, b_lp = obs.reshape(-1, 61), actions.reshape(-1, 14), logprobs.reshape(-1)
        b_adv, b_ret, b_val = adv.reshape(-1), ret.reshape(-1), values.reshape(-1)
        idx = np.arange(batch)
        clipfracs, approx_kl = [], torch.tensor(0.0)
        for epoch in range(args.update_epochs):
            np.random.shuffle(idx)
            for s in range(0, batch, minibatch):
                mb = idx[s:s + minibatch]
                _, new_lp, ent, new_v = agent.act(b_obs[mb], b_act[mb])
                logratio = new_lp - b_lp[mb]
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs.append(((ratio - 1).abs() > args.clip_coef).float().mean().item())
                mb_adv = b_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)).mean()
                v_unc = (new_v - b_ret[mb]) ** 2
                v_clip = b_val[mb] + torch.clamp(new_v - b_val[mb], -10, 10)
                v_loss = 0.5 * torch.max(v_unc, (v_clip - b_ret[mb]) ** 2).mean()
                loss = args.vf_coef * v_loss if warmup else pg - args.ent_coef * ent.mean() + args.vf_coef * v_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                opt.step()
                with torch.no_grad():
                    agent.logstd.clamp_(min=float(np.log(args.min_std)))
            if args.target_kl and approx_kl > args.target_kl and not warmup:
                break

        sps = int(global_step / (time.time() - t0))
        writer.add_scalar("charts/upright_fraction", np.mean(upright_frac), global_step)
        writer.add_scalar("charts/action_std", agent.logstd.exp().mean().item(), global_step)
        writer.add_scalar("charts/SPS", sps, global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
        ep = f"return {np.mean(ep_returns):8.1f}" if ep_returns else "return      n/a"
        print(f"iter {it:4d}/{iters} | step {global_step:8d} | {ep} | upright {np.mean(upright_frac):.2f} | "
              f"std {agent.logstd.exp().mean().item():.3f} | kl {approx_kl.item():.4f} | SPS {sps}"
              f"{' | critic warm-up' if warmup else ''}", flush=True)
        if it % args.save_every == 0:
            save(agent, f"{run_dir}/policy.pt", args)

    save(agent, f"{run_dir}/policy.pt", args)
    print(f"checkpoint saved to {run_dir}/policy.pt")
    if args.onnx_out:
        from export_submission import export_policy

        export_policy(Deployed(agent.actor).eval(), args.onnx_out, obs_dim=61, act_dim=14)
    envs.close()
    writer.close()
