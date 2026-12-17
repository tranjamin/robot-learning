"""PPO for batched GPU environments (gpu_walk.GpuWalkEnv): everything stays on the GPU.

384.195 Robot Learning, Tournament 1.

    from gpu_ppo import GpuPPOConfig, train_gpu_ppo
    best_actor, history = train_gpu_ppo(env, actor, GpuPPOConfig(steps=200_000_000), reward_fn=my_reward,
                                        evaluate=my_eval)

`env` steps all its environments at once and resets finished ones itself. `reward_fn(obs, reward, info)`
returns your reward (a tensor of shape (num_envs,)); without it the environment's default reward is used.
`actor` maps a batch of observations to action means (e.g. walker_net.WalkerMLP for the low level).
`evaluate(actor) -> float` is called every `eval_every` iterations; the best actor is returned, and
`on_best(actor, score)` is called whenever a new best is found (save it there: runs can be stopped).
This is the same algorithm as ppo_vec.py / cleanrl_ppo.py, written for thousands of environments.
"""
import copy
import csv
from dataclasses import dataclass, field
import time

import numpy as np
import torch
import torch.nn as nn
import torchinfo

from torch.utils.tensorboard import SummaryWriter

@dataclass
class GpuPPOConfig:
    steps: int = 100_000_000      # total environment steps (all environments together)
    rollout: int = 24             # steps per environment per iteration
    lr: float = 3e-5              # actor learning rate
    critic_lr: float = 1e-3
    init_std: float = 0.3
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 5
    minibatches: int = 4
    target_kl: float = 0.02
    critic_warmup: int = 5
    squash: bool = False
    eval_every: int = 50
    seed: int = 0
    run_name: str = ""
    warm_start: str | None = None
    num_envs: int = 256
    env_params: dict = field(default_factory=dict)


class _Critic(nn.Module):
    def __init__(self, obs_dim, mean=None, std=None, hidden=(512, 256, 128)):
        super().__init__()
        layers, d = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ELU()]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)
        self.mean, self.std = mean, std

    def forward(self, obs):
        if self.mean is not None:
            obs = (obs - self.mean) / self.std
        return self.net(obs).squeeze(-1)


class Deterministic(nn.Module):
    """The evaluation-time policy: the mean action (tanh-squashed for squash=True)."""

    def __init__(self, actor, squash):
        super().__init__()
        self.actor, self.squash = actor, squash

    def forward(self, obs):
        m = self.actor(obs)
        return torch.tanh(m) if self.squash else m

def train_gpu_ppo(env, actor, cfg: GpuPPOConfig, reward_fn=None, evaluate=None, verbose=True, on_best=None):
    print("start training")
    dev = env.device
    torch.manual_seed(cfg.seed)
    actor = actor.to(dev)
    A = env.num_actions
    log_std = nn.Parameter(torch.full((A,), float(np.log(cfg.init_std)), device=dev))
    mean = getattr(actor, "obs_mean", None)
    std = getattr(actor, "obs_std", None)
    critic = _Critic(env.num_obs, mean, std, hidden=(64, 64)).to(dev)
    actor_opt = torch.optim.Adam(list(actor.parameters()) + [log_std], lr=cfg.lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)
    writer = None
    
    # T1
    if cfg.warm_start is not None:
        try:
            base_model = torch.load(cfg.warm_start)
            # log_std.load_state_dict(base_model["actor_logstd"])
            with torch.no_grad():
                log_std.copy_(base_model["actor_logstd"])
            actor.load_state_dict(base_model["actor_mean"])
            critic.load_state_dict(base_model["critic"])
            print(f"Warm started algorithm from {cfg.warm_start}")
        except Exception as e:
            print("Unable to warm start algorithm, starting from scratch.\nError: ", e)
    
    if cfg.run_name:
        writer = SummaryWriter(f"runs/{cfg.run_name}")
        writer.add_text(
            "hyperparameters",
            "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(cfg).items()])),
        )
    
        writer.add_text("agent model", str(torchinfo.summary(
            actor,
            verbose=2,
            input_size=(1, env.num_obs),
            col_names=("input_size", "output_size")
        )))
        writer.add_text("critic model", str(torchinfo.summary(
            critic,
            verbose=2,
            input_size=(1, env.num_obs),
            col_names=("input_size", "output_size")
        )))


    best_score = evaluate(Deterministic(actor, cfg.squash)) if evaluate else -np.inf
    best_state = copy.deepcopy(actor.state_dict())
    best_critic = copy.deepcopy(critic.state_dict())
    best_logstd = log_std.detach().clone()
    
    if verbose and evaluate:
        print(f"start: eval {best_score:.4f}", flush=True)

    N, T = env.N, cfg.rollout
    obs = env.reset()
    iters = max(1, cfg.steps // (N * T))
    t0 = time.time()
    
    prev_obs = None
    prev_info = None
    has_reset = torch.ones(N, dtype=torch.bool, device=dev) 
    
    for it in range(1, iters + 1):
        O = torch.zeros(T, N, env.num_obs, device=dev)
        U = torch.zeros(T, N, A, device=dev)
        LP, Rw, D, V, TV = (torch.zeros(T, N, device=dev) for _ in range(5))
        with torch.no_grad():
            for t in range(T):
                dist = torch.distributions.Normal(actor(obs), log_std.exp())
                u = dist.sample()
                O[t], U[t], LP[t], V[t] = obs, u, dist.log_prob(u).sum(-1), critic(obs)
                nobs, r, term, trunc, info = env.step(torch.tanh(u) if cfg.squash else u)
                
                if prev_obs is None:
                    prev_obs = obs.clone()
                    prev_info = {
                        k: v.detach().clone() if isinstance(v, torch.Tensor) else v
                        for k, v in info.items()
                    }
                
                if reward_fn is not None:
                    r = reward_fn(obs, r, info, writer=writer, global_step=(it-1)*N*t, prev_obs=prev_obs, prev_info=prev_info, has_reset=has_reset)
                    
                prev_obs = obs.detach().clone()
                prev_info = {
                    k: v.detach().clone() if isinstance(v, torch.Tensor) else v
                    for k, v in info.items()
                }
                has_reset = (term | trunc)
                    
                # bootstrap through time-limit truncations from the final observation
                if trunc.any():
                    r = r + cfg.gamma * trunc.float() * critic(info.get("final_obs", nobs))
                Rw[t], D[t] = r, (term | trunc).float()
                obs = nobs
            next_v = critic(obs)
            adv = torch.zeros(T, N, device=dev)
            gae = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nv = next_v if t == T - 1 else V[t + 1]
                nonterm = 1.0 - D[t]
                gae = Rw[t] + cfg.gamma * nv * nonterm - V[t] + cfg.gamma * cfg.lam * nonterm * gae
                adv[t] = gae
            ret = adv + V
        Ob, Ub, LPb, ADV, RET = O.flatten(0, 1), U.flatten(0, 1), LP.flatten(), adv.flatten(), ret.flatten()
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        
        # Logging only
        clipfracs = []
        approx_kls = []
        old_approx_kls = []
        v_losses = []
        pg_losses = []

        for _ in range(cfg.epochs):
            kls = []
            for mb in torch.randperm(len(Ob), device=dev).chunk(cfg.minibatches):
                v_loss = ((critic(Ob[mb]) - RET[mb]) ** 2).mean()
                v_losses.append(v_loss.detach())
                critic_opt.zero_grad()
                v_loss.backward()
                critic_opt.step()
                if it > cfg.critic_warmup:
                    dist = torch.distributions.Normal(actor(Ob[mb]), log_std.exp())
                    logp = dist.log_prob(Ub[mb]).sum(-1)
                    ratio = torch.exp(logp - LPb[mb])
                    pg = -torch.min(ratio * ADV[mb], torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * ADV[mb]).mean()
                    pg_losses.append(pg.detach())
                    
                    # Logging only
                    with torch.no_grad():
                        old_approx_kl = (-logp + LPb[mb]).mean()
                        approx_kl = ((ratio - 1) - (logp - LPb[mb])).mean()
                        clipfrac = ((ratio - 1.0).abs() > cfg.clip).float().mean()
                    
                    approx_kls.append(approx_kl.detach())
                    old_approx_kls.append(old_approx_kl.detach())
                    clipfracs.append(clipfrac.detach())
                    
                    actor_opt.zero_grad()
                    pg.backward()
                    nn.utils.clip_grad_norm_(list(actor.parameters()) + [log_std], 0.5)
                    actor_opt.step()
                    
                    # kls.append(float((LPb[mb] - logp.detach()).mean()))
                    kls.append(approx_kl.detach())
            if kls and cfg.target_kl is not None:
                mean_kl = torch.stack(kls).mean().item()
                if mean_kl > cfg.target_kl:
                    break
        steps_done = it * N * T
        rew = float(Rw.mean())
        
        # Aggregate logging metrics
        sps = int(steps_done / (time.time() - t0))

        v_loss_mean = torch.stack(v_losses).mean().item() if v_losses else 0.0
        pg_loss_mean = torch.stack(pg_losses).mean().item() if pg_losses else 0.0
        approx_kl_mean = torch.stack(approx_kls).mean().item() if approx_kls else 0.0
        old_approx_kl_mean = torch.stack(old_approx_kls).mean().item() if old_approx_kls else 0.0
        clipfrac_mean = torch.stack(clipfracs).mean().item() if clipfracs else 0.0
        
        entropy = (log_std + 0.5 * (1.0 + np.log(2.0 * np.pi))).sum().item()
        
        if writer:
            writer.add_scalar("charts/learning_rate", actor_opt.param_groups[0]["lr"], steps_done)
            writer.add_scalar("losses/value_loss", v_loss_mean, steps_done)
            writer.add_scalar("losses/policy_loss", pg_loss_mean, steps_done)
            writer.add_scalar("losses/entropy", entropy, steps_done)
            writer.add_scalar("losses/old_approx_kl", old_approx_kl_mean, steps_done)
            writer.add_scalar("losses/approx_kl", approx_kl_mean, steps_done)
            writer.add_scalar("losses/clipfrac", clipfrac_mean, steps_done)
            writer.add_scalar("charts/SPS", sps, steps_done)
            writer.add_scalar("charts/rew_per_step", rew, steps_done)
        
        msg = (f"iter {it:5d}/{iters} | steps {steps_done:11,d} | reward/step {rew:7.3f} | "
               f"{steps_done / (time.time() - t0):9,.0f} steps/s | std {log_std.exp().mean():.3f}")
        if evaluate and (it % cfg.eval_every == 0 or it == iters):
            score = evaluate(Deterministic(actor, cfg.squash))
            msg += f" | eval {score:.4f}"
            if score >= best_score:
                best_score, best_state = score, copy.deepcopy(actor.state_dict())
                best_critic = copy.deepcopy(critic.state_dict())
                best_logstd = log_std.detach().clone()
                
                msg += " (best)"
                if on_best is not None:                      # save it now: a run can be stopped any time
                    on_best(Deterministic(actor, cfg.squash), score)
            if writer:
                writer.add_scalar("charts/eval_score", score, steps_done)
        if verbose:
            print(msg, flush=True)
            
    model_path = f"runs/{cfg.run_name}/model.gpu_model"
    torch.save({
        "actor_mean": best_state,
        "critic": best_critic,
        "actor_logstd": best_logstd
    }, f"runs/{cfg.run_name}/saved_model.model")
    print(f"model saved to {model_path}")
            
    actor.load_state_dict(best_state)
    return Deterministic(actor, cfg.squash), None
