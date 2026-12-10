# CleanRL PPO (continuous actions) for Tournament 1.
# Source: https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_continuous_action.py
# (MIT License, Copyright (c) 2019 CleanRL developers; see LICENSE_cleanrl). Docs and results:
# https://docs.cleanrl.dev/rl-algorithms/ppo/#ppo_continuous_actionpy
#
# Changes for Tournament 1 are marked "# T1:". They are the same for any CleanRL script you want to use
# (SAC, TD3, DDPG, ... from https://github.com/vwxyzjn/cleanrl/tree/master/cleanrl):
#   1. `import t1_envs` registers the tournament env ids (T1/LowStand-v0, T1/HighForward-v0).
#   2. gymnasium 1.x API (CleanRL targets 0.29): TransformObservation needs the observation space,
#      the vector env uses SAME_STEP autoreset, episode statistics are read from infos["final_info"].
#   3. AsyncVectorEnv (one CPU process per env: the simulator is the bottleneck), CPU by default,
#      no wandb / Hugging Face upload.
#   4. --onnx-out: export the deterministic policy (with the observation normalisation inside) to ONNX.
#
#   python cleanrl_ppo.py --env-id T1/LowStand-v0 --num-envs 8 --total-timesteps 500000 --onnx-out low_stand.onnx
#   python cleanrl_ppo.py --env-id T1/HighForward-v0 --num-envs 8 --num-steps 64 --total-timesteps 120000 --onnx-out high_forward.onnx
#   tensorboard --logdir runs        (or: make tensorboard)
import copy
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

import t1_envs  # T1: registers the tournament env ids


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = False  # T1: the simulator runs on the CPU
    """if toggled, cuda will be enabled by default"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    save_model: bool = True
    """whether to save model into the `runs/{run_name}` folder"""
    onnx_out: str = None  # T1
    """write the deterministic policy to this .onnx file (e.g. low.onnx, high.onnx)"""

    # Algorithm specific arguments
    env_id: str = "T1/LowStand-v0"  # T1
    """the id of the environment"""
    total_timesteps: int = 1000000
    """total timesteps of the experiments"""
    learning_rate: float = 3e-4
    """the learning rate of the optimizer"""
    num_envs: int = 1
    """the number of parallel game environments"""
    num_steps: int = 2048
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 32
    """the number of mini-batches"""
    update_epochs: int = 10
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """the surrogate clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.0
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float = None
    """the target KL divergence threshold"""
    hidden_size: int = 64
    """width of the two hidden layers of the actor and the critic (64 = original CleanRL)"""
    init_logstd: float = 0.0
    """initial log of the exploration std (0.0 = std 1.0; -1.0 = std 0.37, gentler for joint control)"""

    # Plateau detection ("stuck"): watch a smoothed episodic return; if it has not beaten its best by
    # plateau_tol (relative) for plateau_window iterations, add plateau_boost to the exploration log-std
    # (compensate). After plateau_max_boosts boosts with still no improvement, stop training early.
    # The best policy so far is always exported to <onnx_out stem>_best.onnx.
    init_from: str = None
    """warm start: a .cleanrl_model of an earlier run (its .obs_rms.pt next to it is loaded too)"""
    reset_logstd: bool = True
    """with --init-from: set the exploration std back to init_logstd (a new curriculum stage needs exploring)"""
    plateau_window: int = 0
    """iterations without improvement that count as stuck (0 = off)"""
    plateau_tol: float = 0.02
    """relative improvement of the smoothed return that counts as progress"""
    plateau_warmup: int = 50
    """iterations before plateau detection starts"""
    plateau_boost: float = 0.3
    """added to the exploration log-std when stuck (0.3 = std x1.35), capped at std 1.0"""
    plateau_max_boosts: int = 3
    """stuck again after this many boosts -> stop early"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""


def make_env(env_id, idx, capture_video, run_name, gamma):
    def thunk():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array", run_name=run_name)
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id, run_name=(run_name if idx==0 else None))
        env = gym.wrappers.FlattenObservation(env)  # deal with dm_control's Dict observation space
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = gym.wrappers.ClipAction(env)
        env = gym.wrappers.NormalizeObservation(env)
        env = gym.wrappers.TransformObservation(env, lambda obs: np.clip(obs, -10, 10), env.observation_space)  # T1
        env = gym.wrappers.NormalizeReward(env, gamma=gamma)
        env = gym.wrappers.TransformReward(env, lambda reward: np.clip(reward, -10, 10))
        return env

    return thunk


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    def __init__(self, envs, hidden=64, init_logstd=0.0):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, np.prod(envs.single_action_space.shape)), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.full((1, int(np.prod(envs.single_action_space.shape))), float(init_logstd)))

    def get_value(self, x):
        return self.critic(x)

    def get_action_and_value(self, x, action=None):
        action_mean = self.actor_mean(x)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic(x)


if __name__ == "__main__":
    args = tyro.cli(Args)
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size
    run_name = f"{args.env_id.replace('/', '_')}__{args.exp_name}__{args.seed}__{int(time.time())}"  # T1
    t1_envs.describe(args.env_id)  # T1: print the observation and action names
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # env setup
    envs = gym.vector.AsyncVectorEnv(  # T1: one process per env, SAME_STEP autoreset as in gymnasium 0.29
        [make_env(args.env_id, i, args.capture_video, run_name, args.gamma) for i in range(args.num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"

    agent = Agent(envs, args.hidden_size, args.init_logstd).to(device)
    try:  # the task may say what a fresh network should output at first (t1_envs.JointTargetAction.init_action)
        init_action = gym.make(args.env_id).get_wrapper_attr("init_action")
    except AttributeError:
        init_action = None
    if init_action is not None and not args.init_from:
        with torch.no_grad():
            agent.actor_mean[-1].bias.copy_(torch.as_tensor(init_action, dtype=torch.float32))
        print("actor output starts at the task's init_action", flush=True)
    if args.init_from:  # warm start from an earlier stage: network weights + observation statistics
        loaded, own = torch.load(args.init_from, map_location=device), agent.state_dict()
        for k, v in loaded.items():  # same shapes: copy; different (e.g. 14 -> 15 outputs): copy the overlap
            if own[k].shape == v.shape:
                own[k] = v
            else:
                sl = tuple(slice(0, min(x, y)) for x, y in zip(own[k].shape, v.shape))
                own[k][sl] = v[sl]
                print(f"  {k}: {tuple(v.shape)} -> {tuple(own[k].shape)} (overlap copied, rest fresh)")
        agent.load_state_dict(own)
        try:  # start values for outputs the loaded network did not have (t1_envs.GatedWalkerAction: the switch)
            for i, b in gym.make(args.env_id).get_wrapper_attr("extra_output_bias").items():
                if i >= loaded["actor_mean.4.bias"].shape[0]:
                    with torch.no_grad():
                        agent.actor_mean[-1].bias[i] = b
                        agent.actor_mean[-1].weight[i] *= 0.1
        except AttributeError:
            pass
        rms_path = args.init_from.replace(".cleanrl_model", ".obs_rms.pt")
        if os.path.exists(rms_path):
            envs.set_attr("obs_rms", torch.load(rms_path, weights_only=False))
        else:
            print(f"WARNING: {rms_path} not found, observation statistics start fresh")
        if args.reset_logstd:
            with torch.no_grad():
                agent.actor_logstd.fill_(args.init_logstd)
        print(f"warm start from {args.init_from}", flush=True)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    def save_checkpoint(path):  # network weights + the observation statistics of env 0 (needed to warm-start)
        torch.save(agent.state_dict(), path)
        torch.save(envs.get_attr("obs_rms")[0], path.replace(".cleanrl_model", ".obs_rms.pt"))

    # ALGO Logic: Storage setup
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)

    # TRY NOT TO MODIFY: start the game
    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)

    from export_submission import export_policy

    def export_onnx(path):  # T1: deterministic policy for the race: normalise -> actor mean -> clip -> scale
        rms = envs.get_attr("obs_rms")[0]  # the observation statistics of env 0
        try:  # the action wrapper's scaling (t1_envs.JointTargetAction / CommandAction) goes into the network
            scale = torch.tensor(gym.make(args.env_id).get_wrapper_attr("deploy_scale"), dtype=torch.float32)
        except AttributeError:
            scale = torch.tensor(1.0)

        class Deployed(nn.Module):
            def __init__(self):
                super().__init__()
                self.actor_mean = copy.deepcopy(agent.actor_mean).cpu()
                self.register_buffer("mean", torch.tensor(rms.mean, dtype=torch.float32))
                self.register_buffer("std", torch.tensor(np.sqrt(rms.var + 1e-8), dtype=torch.float32))
                self.register_buffer("scale", scale)

            def forward(self, obs):
                x = torch.clamp((obs - self.mean) / self.std, -10.0, 10.0)
                return self.scale * torch.clamp(self.actor_mean(x), -1.0, 1.0)

        obs_dim, act_dim = envs.single_observation_space.shape[0], envs.single_action_space.shape[0]
        module = Deployed().eval()
        try:  # the task may wrap the network into a bigger deployed policy (t1_envs.GatedWalkerAction: + base_walker)
            make_deployed = gym.make(args.env_id).get_wrapper_attr("make_deployed")
        except AttributeError:
            make_deployed = None
        if make_deployed is not None:
            module.register_buffer("scale", torch.tensor(1.0))      # the wrapper applies its own scale
            module = make_deployed(module).eval()
        export_policy(module, path, obs_dim=obs_dim, act_dim=getattr(module, "act_dim", act_dim))

    best_path = (os.path.splitext(args.onnx_out)[0] + "_best.onnx") if args.onnx_out else None
    ema_return, best_ema, since_best, boosts, last_best_export = None, -np.inf, 0, 0, -np.inf

    for iteration in range(1, args.num_iterations + 1):
        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        ep_returns, ep_lengths = [], []  # T1
        successes = []  # stage success (sitting / standing) each step, if the env reports it
        heights = []  # trunk height (m) seen this iteration, if the env reports it (low-level tasks)
        for step in range(0, args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            # ALGO LOGIC: action logic
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
            next_done = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(next_done).to(device)

            if "height_m" in infos:  # the low-level env reports the trunk height every step
                mask = np.asarray(infos.get("_height_m", np.ones(args.num_envs, dtype=bool)), dtype=bool)
                heights.extend(np.asarray(infos["height_m"], dtype=float)[mask].tolist())
            if "stage_success" in infos:
                successes.extend(np.asarray(infos["stage_success"], dtype=float).tolist())

            if "final_info" in infos and "episode" in infos["final_info"]:  # T1: gymnasium 1.x info layout
                final = infos["final_info"]
                for i in np.flatnonzero(final["_episode"]):
                    ep_returns.append(float(final["episode"]["r"][i]))
                    ep_lengths.append(int(final["episode"]["l"][i]))
                    writer.add_scalar("charts/episodic_return", final["episode"]["r"][i], global_step)
                    writer.add_scalar("charts/episodic_length", final["episode"]["l"][i], global_step)

        # bootstrap value if not done
        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        # flatten the batch
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # Optimizing the policy and value network
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions[mb_inds])
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()
                agent.actor_logstd.data.clamp_(max=0.0)   # exploration noise never above std 1.0 (an entropy bonus can otherwise blow it up)

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
        writer.add_scalar("losses/explained_variance", explained_var, global_step)
        sps = int(global_step / (time.time() - start_time))  # T1: one line per iteration
        ep = (f"episodes {len(ep_returns):3d} | return {np.mean(ep_returns):8.2f} | length {np.mean(ep_lengths):6.1f}"
              if ep_returns else "episodes   0" + " " * 35)
        h = f"height mean {np.mean(heights):.3f} max {np.max(heights):.3f}" if heights else "height n/a"
        if heights:
            writer.add_scalar("charts/height_mean", np.mean(heights), global_step)
            writer.add_scalar("charts/height_max", np.max(heights), global_step)
        if successes:
            h += f" | success {np.mean(successes):.2f}"
            writer.add_scalar("charts/stage_success", np.mean(successes), global_step)
        print(f"iter {iteration:4d}/{args.num_iterations} | step {global_step:8d} | {ep} | {h} | "
              f"action std {agent.actor_logstd.exp().mean().item():.2f} | SPS {sps}", flush=True)
        writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

        # Plateau detection / compensation / early stop
        if ep_returns:
            r = float(np.mean(ep_returns))
            ema_return = r if ema_return is None else 0.9 * ema_return + 0.1 * r
            writer.add_scalar("charts/return_ema", ema_return, global_step)
        if args.plateau_window > 0 and ema_return is not None and iteration > args.plateau_warmup:
            if ema_return > best_ema + args.plateau_tol * max(abs(best_ema), 1.0) or best_ema == -np.inf:
                best_ema, since_best = ema_return, 0
                if best_path and iteration - last_best_export >= 20:   # do not export every iteration
                    export_onnx(best_path)
                    save_checkpoint(f"runs/{run_name}/best.cleanrl_model")
                    last_best_export = iteration
                    print(f"  new best smoothed return {best_ema:.2f} -> {best_path}", flush=True)
            else:
                since_best += 1
            if since_best >= args.plateau_window:
                if boosts >= args.plateau_max_boosts:
                    print(f"STUCK: no progress for {since_best} iterations after {boosts} exploration boosts "
                          f"(best smoothed return {best_ema:.2f}); stopping early.", flush=True)
                    writer.add_text("plateau", f"stopped early at iteration {iteration}", global_step)
                    break
                boosts += 1
                since_best = 0
                with torch.no_grad():
                    agent.actor_logstd.add_(args.plateau_boost).clamp_(max=0.0)
                print(f"STUCK: no progress for {args.plateau_window} iterations -> boost {boosts}/"
                      f"{args.plateau_max_boosts}: exploration std now {agent.actor_logstd.exp().mean().item():.2f}",
                      flush=True)
                writer.add_scalar("charts/plateau_boosts", boosts, global_step)

    if args.save_model:
        model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
        save_checkpoint(model_path)
        print(f"model saved to {model_path}")

    if args.onnx_out:
        export_onnx(args.onnx_out)
        if best_path and os.path.exists(best_path):
            print(f"best policy (by smoothed return {best_ema:.2f}) is in {best_path}")

    envs.close()
    writer.close()
