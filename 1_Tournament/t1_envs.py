"""Tournament 1 environments for CleanRL (or any gymnasium RL code): wrappers + registered env ids.

384.195 Robot Learning, Tournament 1.

`import t1_envs` registers two small example tasks, one per policy level:

    T1/LowStand-v0     low level  (61 obs -> 14 joint targets, 50 Hz): stand upright, do not fall
    T1/HighForward-v0  high level (the race's 3-number action = walking command, 5 Hz): walk forward
                       at a target speed on flat ground, with checkpoints/base_walker.onnx walking.
                       Its observation is 3 numbers, not the race's 16: it is a drill, not a race.

Train them with CleanRL's PPO:

    python cleanrl_ppo.py --env-id T1/LowStand-v0 --num-envs 8 --total-timesteps 500000 --onnx-out low_stand.onnx
    python cleanrl_ppo.py --env-id T1/HighForward-v0 --num-envs 8 --num-steps 64 --total-timesteps 120000 --onnx-out high_forward.onnx

This file is yours to edit: the two wrapper kinds below are where you define WHAT is learned.
  * Action wrappers turn the network's output in [-1, 1] into the environment's action.
  * Reward wrappers compute the reward from `info` (every raw quantity of the step).
The examples are deliberately small. The race needs a low level that walks, gets up after any
fall and stays up on the course, and a high level that races the whole track: that is your job.
"""
from typing import Any

import gymnasium as gym
import numpy as np
import enum
from torch.utils.tensorboard import SummaryWriter

from env_lowlevel import WalkEnv
from env_tournament import PRACTICE_FIELD, ViennaTournamentEnv  # noqa: F401  (the race: use it for your own tasks)

import common as common

LOW_OBS_NAMES = (["gyro_x", "gyro_y", "gyro_z", "gravity_x", "gravity_y", "gravity_z"]
                 + [f"joint_pos[{j}]" for j in range(14)] + [f"joint_vel[{j}]" for j in range(14)]
                 + [f"last_action[{j}]" for j in range(14)] + ["cmd_vx", "cmd_vy", "cmd_wz"]
                 + [f"reserved[{j}]" for j in range(10)])
LOW_ACTION_NAMES = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
                    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
                    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]
DRILL_OBS_NAMES = ["target_speed / 0.5", "fwd_speed / 0.5", "upright_z"]
HIGH_OBS_NAMES = ["progress_rem", "lat_err", "yaw_err", "in_washboard", "in_hill", "lead_gap", "upright_z",
                  "fwd_speed", "out_of_lane", "rival_fwd", "rival_left", "rival_dist", "clean_fwd", "clean_left",
                  "clean_dist", "takedowns_norm"]
HIGH_ACTION_NAMES = ["fwd_speed -> vx = 0.5 + 1.0 fwd_speed (m/s)", "lat_speed -> vy = 0.5 lat_speed (m/s)", "turn_speed -> wz = 2.5 turn_speed (rad/s)"]


# ------------------------------------------------------------------------------- action wrappers
class JointTargetAction(gym.ActionWrapper):
    """Low level: network output a in [-1, 1]^14 -> joint targets `scale * a` (rad, relative to the
    standing pose). The env accepts [-12, 12] rad; a small range is much easier to explore.
    `deploy_scale` tells cleanrl_ppo.py to put the same scaling into the exported low.onnx."""

    def __init__(self, env, scale=0.3):
        super().__init__(env)
        self.deploy_scale = np.full(14, scale, np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (14,), np.float32)

    def action(self, a):
        return self.deploy_scale * np.clip(a, -1.0, 1.0)


class CommandAction(gym.ActionWrapper):
    """High level: network output a in [-1, 1]^3 -> race action `scale * a` (also in [-1, 1]).
    The race maps it to vx = 0.5 + 1.0 a0, vy = 0.5 a1, wz = 2.5 a2. A small scale on a1, a2
    keeps the random exploration from spinning the duck around; `deploy_scale` goes into high.onnx."""

    def __init__(self, env, scale=(1.0, 0.2, 0.2)):
        super().__init__(env)
        self.deploy_scale = np.asarray(scale, np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)

    def action(self, a):
        return self.deploy_scale * np.clip(a, -1.0, 1.0)


# ------------------------------------------------------------------------------- reward wrappers
class StandUprightReward(gym.Wrapper):
    """Low-level example: +1 per step while upright and tall, small cost for big joint targets.
    The episode ends when the duck falls (trunk tilted or trunk low), so falling loses future reward."""

    def step(self, action):
        obs, _, term, trunc, info = self.env.step(action)
        upright = -info["upright_z"]                          # 1 when upright, 0 on its side
        height = info["height_m"]                             # trunk above the ground; about 0.11 m standing
        fell = upright < 0.7 or height < 0.07
        reward = 1.0 + upright + 5.0 * min(height, 0.11) - 0.01 * float(np.sum(np.square(action)))
        return obs, float(reward), term or fell, trunc, info


class ForwardSpeedReward(gym.Wrapper):
    """High-level example: reward = minus 4 x |forward speed - target speed| per step, minus 2 per fall."""

    def step(self, action):
        obs, _, term, trunc, info = self.env.step(action)
        reward = -4.0 * abs(info["speed"] - info["target"]) - (2.0 if info["fallen"] else 0.0)
        return obs, float(reward), term, trunc, info

class CustomLowLevelReward(gym.Wrapper):   
    def __init__(self, env: gym.Env[Any, Any], writer=None):
        super().__init__(env)
        self.writer: None | SummaryWriter = writer
        self.writer_step = 0
        
        self.prev_obs = None
        self.prev_info = None
        self.has_reset = 1

    def step(self, action):
        
        obs, init_rew, term, trunc, info = self.env.step(action)
        
        reward = common.low_level_reward(obs, info, writer=self.writer, writer_step=self.writer_step, prev_obs=self.prev_obs, prev_info=self.prev_info, has_reset=self.has_reset)
        self.prev_obs = obs
        self.prev_info = info
        self.has_reset = term | trunc
        self.writer_step += 1
                    
        # modifies the observed reward
        return obs, reward, term or info["fallen"], trunc, info

class CustomHighLevelReward(gym.Wrapper):   
    def __init__(self, env: gym.Env[Any, Any], writer=None):
        super().__init__(env)
        self.writer: None | SummaryWriter = writer
        self.writer_step = 0
        
        self.prev_obs = None
        self.prev_info = None
        self.has_reset = 1
    
    def step(self, action):
        obs, _, term, trunc, info = self.env.step(action)
                
        reward = common.high_level_reward(obs, info, writer=self.writer, writer_step=self.writer_step, prev_obs=self.prev_obs, prev_info=self.prev_info, has_reset=self.has_reset)
        self.prev_obs = obs
        self.prev_info = info
        self.has_reset = term | trunc
        
        self.writer_step += 1
                        
        # return obs, reward, term or info["fallen"], trunc, info
        return obs, reward, term, trunc, info

# ----------a--------------------------------------------------------------------- a drill env
class ForwardSpeedDrill(gym.Env):
    """One duck on flat ground, driven through the race's high-level action at 5 Hz.

    observation (3): target speed / 0.5, measured forward speed / 0.5, upright_z (-1 = upright)
    action (3, in [-1, 1]): the race's high-level action -> (vx, vy, wz) exactly as in the race
    The target speed (0.1 to 0.4 m/s) changes every 3 s; an episode lasts 12 s.
    """

    metadata = {"render_modes": ["rgb_array"]}
    TARGETS = (0.1, 0.2, 0.3, 0.4)

    def __init__(self, render_mode=None, low_level=None):
        from env_tournament import as_low_level, map_command

        self.walk = WalkEnv(fallen_start=0.0, episode_s=1e6, render_mode=render_mode)
        low = as_low_level(low_level)
        self.low = low.act if hasattr(low, "act") else low
        self.map_command = map_command
        self.render_mode = render_mode
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (3,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
        self._last_subframes = []

    def _obs(self):
        return np.array([self.target / 0.5, self.speed / 0.5, self.upright], np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.obs61, _ = self.walk.reset(seed=int(self.np_random.integers(1 << 30)), options={"start": "stand"})
        self.t, self.speed, self.upright = 0, 0.0, -1.0
        self.target = float(self.np_random.choice(self.TARGETS))
        return self._obs(), {}

    def step(self, action):
        command = np.array(self.map_command(action))      # the same mapping the race uses
        self.walk.fixed_command = command
        self.walk.command = command.copy()
        speeds, self._last_subframes = [], []
        for sub in range(10):                              # one high-level step = 10 low-level steps
            self.obs61, _, _, _, info = self.walk.step(self.low(self.obs61))
            speeds.append(info["vel_body"][0])
            if self.render_mode == "rgb_array" and sub % 2 == 1:
                self._last_subframes.append(self.walk.render())
        self.speed, self.upright = float(np.mean(speeds)), float(info["upright_z"])
        target = self.target
        self.t += 1
        if self.t % 15 == 0:                               # new target every 3 s
            self.target = float(self.np_random.choice(self.TARGETS))
        info = {"speed": self.speed, "target": target, "fallen": info["fallen"], "command": command}
        return self._obs(), 0.0, False, self.t >= 60, info

    def render(self):
        return self.walk.render()

# ------------------------------------------------------------------------------- example tasks
def make_low_stand(render_mode=None, terrain="flat", scale=0.3):
    """Start standing, zero walking command, 5 s: stay upright."""
    env = WalkEnv(terrain=terrain, fallen_start=0.0, sit_start=0.0, fixed_command=(0.0, 0.0, 0.0),
                  episode_s=5.0, render_mode=render_mode)
    return StandUprightReward(JointTargetAction(env, scale=scale))


def make_high_forward(render_mode=None, low_level=None, scale=(1.0, 0.2, 0.2)):
    """Forward-speed drill, base_walker (or `low_level`) walking. For the race itself use
    ViennaTournamentEnv(lane="random", low_level=..., opponents=...) with your own wrappers."""
    return ForwardSpeedReward(CommandAction(ForwardSpeedDrill(render_mode, low_level), scale=scale))

def make_custom_lowlevel_task(
        render_mode=None, 
        terrain=common.LowLevelDefaults.TERRAIN,
        scale=common.LowLevelDefaults.SCALE,
        run_name=None,
        fallen_start=common.LowLevelDefaults.FALLEN_START, 
        sit_start=common.LowLevelDefaults.SIT_START, 
        episode_s=common.LowLevelDefaults.EPISODE_S, 
    ):

    return CustomLowLevelReward(
        JointTargetAction(
            WalkEnv(
                terrain=terrain, 
                fallen_start=fallen_start, 
                sit_start=sit_start, 
                fixed_command=(0.0, 0.0, 0.0),
                episode_s=episode_s, 
                render_mode=render_mode
            ), scale=scale
        ),
        writer=(SummaryWriter(f"runs/{run_name}") if run_name else None)                 
    )

def make_custom_highlevel_task(
    render_mode: str | None = None, 
    low_level: str | None = common.HighLevelDefaults.LOW_LEVEL, 
    lane: str | int = common.HighLevelDefaults.LANE,
    opponents: tuple = common.HighLevelDefaults.OPPONENTS,
    episode_timeout: float = common.HighLevelDefaults.EPISODE_TIMEOUT,
    scale=common.HighLevelDefaults.SCALE,
    run_name=None
    ):
    """
    Our custom training for the high level task, trained in the vienna tournament environment.
    
    Parameters:
        render_mode: "rgb_array" to support generation of videos, None otherwise
        low_level: the path to the low level policy to use. To use the default policy (base_walker.onnx), use None
        lane: the lane to train the duck on. By default, "random"
        opponents: the three opponents to use in the race. By default, ("clean", "clean", "clean")
        episode_timeout: how long to run each episode for. 100s by default
        scale: 
        run_name: the name of this run
    """
    
    return CustomHighLevelReward(
        CommandAction(
            ViennaTournamentEnv(
                lane=lane,
                low_level=low_level,
                opponents=opponents,
                render_mode=render_mode,
                max_episode_s=episode_timeout
            ), scale=scale
        ),
        writer=(SummaryWriter(f"runs/{run_name}") if run_name else None)
    )

gym.register("T1/LowStand-v0", entry_point=make_low_stand)                          # 250 steps (5 s)
gym.register("T1/HighForward-v0", entry_point=make_high_forward)                     # 60 steps (12 s)

gym.register("T1/CustomLowLevel-v0", entry_point=make_custom_lowlevel_task)
gym.register("T1/CustomHighLevel-v0", entry_point=make_custom_highlevel_task)

NAMES = {
    "T1/LowStand-v0": (LOW_OBS_NAMES, LOW_ACTION_NAMES),
    "T1/HighForward-v0": (DRILL_OBS_NAMES, HIGH_ACTION_NAMES),
    "T1/CustomLowLevel-v0": (LOW_OBS_NAMES, LOW_ACTION_NAMES),
    "T1/CustomHighLevel-v0": (HIGH_OBS_NAMES, HIGH_ACTION_NAMES)
}


def describe(env_id):
    """Print the observation and action of an env id (names, if known)."""
    env = gym.make(env_id)
    obs_names, act_names = NAMES.get(env_id, ([], []))
    
    print("------------------ Description of Environment ------------------")
    print(f"Environment ID: {env_id}")
    print(f"Observation Space: Shape {env.observation_space.shape}")
    print(f"Action Space: Shape {env.action_space.shape} Range [{env.action_space.low.min():g}, {env.action_space.high.max():g}]")
    if obs_names:
        print("Observations:", ", ".join(obs_names) if len(obs_names) <= 16 else
              ", ".join(obs_names[:6]) + ", joint_pos[0..13], joint_vel[0..13], last_action[0..13], "
              "cmd_vx, cmd_vy, cmd_wz, reserved[0..9]")
        print("Actions:", ", ".join(f"[{i}] {n}" for i, n in enumerate(act_names)))
    
    env.reset()
    _, _, term, _, info = env.step([0]*env.action_space.shape[0])
    
    print("Additional Info:", ", ".join(info.keys()))
    print("----------------------------------------------------------------")
    env.close()
