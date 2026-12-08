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

PI = 3.14159

class HighLevelObs(enum.Enum):
    """
    The meaning of each index in a high-level observation
    """
    
    PROGRESS_REM=0 # race distance left as a fraction of race length (0 = at the finish line)
    LAT_ERR=1 # sideways offset from lane centre (left = +ve), in metres / 0.5 - lane boundary at +-0.52 
    YAW_ERR=2 # angular error of duck relative to current track tangent (+ve is clockwise), normalised to [-1, 1]
    IN_WASHBOARD=3 # 1 if on the washboard segment, 0 otherwise
    IN_HILL=4 # 1 if on the hill segment, 0 otherwise
    LEAD_GAP=5 # how far the leader is in front of us, in metres/4 and clipped to [-1, 1]
    UPRIGHT_Z=6 # the tilt of the duck, -1 if upright to 0 if horizontal
    FWD_SPEED=7 # the forward speed of the duck, in mps/0.6, clipped to [-1, 1]
    OUT_OF_LANE=8 # 1 if out of the lane, 0 otherwise
    RIVAL_FWD=9 # how far ahead the nearest rival duck is
    RIVAL_LEFT=10 # how far left the nearest rival duck is
    RIVAL_DIST=11 # how far the nearest rival duck is
    CLEAN_FWD=12 # how far ahead the nearest clean duck is
    CLEAN_LEFT=13 # how far left the nearest clean duck is
    CLEAN_DIST=14 # how far the nearest clean duck is
    TAKEDOWN_NORMS=15 # how many takedowns caused, min(1, n/2)
    
class HighLevelAct(enum.Enum):
    """
    The meaning of each index in a high-level action
    """
    
    SPEED_FWD=0 # forward duck speed, [-0.5, 1.5]
    SPEED_LAT=1 # lateral duck speed (left = +ve) [-0.5, 0.5]
    SPEED_ANG=2 # turning rate (ccw = +ve) [-2.5, 2.5]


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
HIGH_ACTION_NAMES = ["a0 -> vx = 0.5 + 1.0 a0 (m/s)", "a1 -> vy = 0.5 a1 (m/s)", "a2 -> wz = 2.5 a2 (rad/s)"]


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
    """
    Our custom low-level reward.
    
    Factors to consider:
    
    How close are our joints to the optimal standing position? We want this factor to be high enough to "teach" the duck what a good standing pose is. but we don't want this to be active at all when it has fallen down, and we don't want it to restrict the duck's choice of pose too much
        - this factor is given by np.mean(np.square(obs[6:20])) / PI**2
    
    How high is the duck? In general this is an important factor, to teach the duck to raise its body. But making sure the duck is at maximum height is not a priority, as crouching is also valid. But we need this factor to prevent the duck from learning that sitting is optimal
        - this factor is given by info["height_m"] / 0.11
        
    How upright is the duck? This is very important, because it encourages stability and the duck to be upright.
        - this factor is given by -info["upright_z"]
    
    How quickly are our joints changing? This is important at the end to prevent jittering, but very bad at the start because it will hinder exploration.
        - this factor is given by np.mean(np.square(obs[20:34])) / PI**2
    
    How quickly are our target angles changing? This is important also to prevent jittering and maintain smoothness, and also somewhat at the start to improve training
        - this factor is given by np.mean(np.square(obs[6:20] - obs[34:48])) / PI**2
    
    Has our robot recently fallen? This may be very important to prevent the robot from falling down once it is standing
        - this factor is given by info["fallen"]
        
    Is our robot in the fallen state? This might be important to switch between two reward structures
        - this factor is given by info["upright_z"] < 0.7 or info["height_m"] < 0.07
    """
    
    def __init__(self, env: gym.Env[Any, Any], writer=None):
        super().__init__(env)
        self.writer: None | SummaryWriter = writer
        self.writer_step = 0

    def step(self, action):
        
        obs, init_rew, term, trunc, info = self.env.step(action)
        
        """
        info consists of
            command
            vel_body
            yaw_rate
            upright_z
            height_m
            torque - 
            fallen - whether the duck has fallen or not
            falls - number of times the duck has fallen
            """

        upright = -info["upright_z"] # 1 when upright, 0 on its side
        height = info["height_m"] / 0.11 # trunk above the ground; about 0.11 m standing   
        
        on_ground = height < 0.07 / 0.11 and upright < 0.7
        sitting = height < 0.07 / 0.11 and upright >= 0.7
        standing = height > 0.1/0.11
        
        joint_err_mse = np.mean(np.square(np.array(obs[6:20]))) / 3.14**2
        joint_vel_mse = np.mean(np.square(np.array(obs[20:34]))) / 3.14**2
        smooth_mse = np.mean(np.square(obs[6:20] - obs[34:48])) / 3.14**2
        
        # sitting policy
        # TODO: THIS IS WHERE YOU EDIT THE COMPONENTS OF THE REWARD FUNCTION 
        # reward_components = {
        #     "upright_pen": 0.3 * upright**2,
        #     "height_pen": (0.5 * height) if upright >= 0.7 else 0.0,
        #     "joint_optimality_pen": (-1.5 * joint_err_mse) if standing else 0.0,
        #     "joint_velocity_pen": (-0.15 * joint_vel_mse) if standing else 0.0,
        #     "torque_smoothness_pen": 0.02 * smooth_mse
        # }
        
        # TODO: THIS IS WHERE YOU EDIT THE COMPONENTS OF THE REWARD FUNCTION 
        reward_components = {
            "upright_pen": 0.3 * upright**2,
            "height_pen": (3.2 * height) if upright >= 0.7 else (1.4 * height),
            "joint_optimality_pen": (-1.5 * joint_err_mse) if standing else 0.0,
            "joint_velocity_pen": (-0.15 * joint_vel_mse) if standing else 0.0,
            "torque_smoothness_pen": 0.02 * smooth_mse
        }
        
        if self.writer is not None:                        
            for i in ["fallen", "falls"]:
                if info[i] is not None:
                    self.writer.add_scalar(f"!Observations/{i}", np.array(info[i]), self.writer_step)
                
            self.writer.add_scalars("!Rewards/all_contributions", reward_components, self.writer_step)
            
            self.writer.add_scalar("!Observations/upright_z", upright, self.writer_step)
            self.writer.add_scalar("!Observations/height_m", height, self.writer_step)
            self.writer.add_scalar("!Observations/on_ground", on_ground, self.writer_step)
            self.writer.add_scalar("!Observations/sitting", sitting, self.writer_step)
            self.writer.add_scalar("!Observations/standing", standing, self.writer_step)
            
            self.writer.add_scalars("!Rewards/upright", {
                "penalty": reward_components["upright_pen"],
                "measurement": upright
            }, self.writer_step)
            
            self.writer.add_scalars("!Rewards/height", {
                "penalty": reward_components["height_pen"],
                "measurement": height
            }, self.writer_step)
                       
            self.writer_step += 1
                    
        # modifies the observed reward
        return obs, sum(reward_components.values()), term, trunc, info

def lat_penalty(
    lat_err: float, 
    lat_beta: float = 0.05,
    lat_rect: float = 1.0,
    lat_weight: float = 1.0,
    ) -> float:
    """
    A penalty which keeps the duck in its lane.
    
    Parameters:
        lat_err: the distance in (metres/0.5) from the lane centre. edge is at +-0.52
        
    The lateral error penalty currently uses a bilateral softplus (essentially relu + smoothing). its key characteristics are:
        formula: beta * ln(1 + exp(1/b(|x| - 0.52)))
        approx 0 penalty when |x| < 0.52
        approx linear penalty when |x| > 0.52 (not sure if quadratic penalty is better)
        small smoothing at the border, with softplus(0.52) = beta * ln(2)
        
    We could also add a rect penalty, but not sure if the smoothness of this makes training unstable
    
    Returns: a (negative) reward
    """
    
    LANE_EDGE = 0.52
    
    # lat_softplus_penalty = lat_beta * np.log(1 + np.exp(1/lat_beta*(np.abs(lat_err) - LANE_EDGE)))
    # rect_penalty = lat_rect if (np.abs(lat_err) > LANE_EDGE) else 0
    
    # lat_penalty: float = -lat_weight * (rect_penalty)
    
    # lat_penalty = -lat_weight * (lat_err/LANE_EDGE)**2
    
    return lat_penalty

def yaw_penalty(
    yaw_err: float,
    yaw_weight: float = 1.0,
    ) -> float:
    """
    A penalty which keeps the duck in its lane.
    
    Parameters:
        yaw_err: the angle offset to the track tangent, normalised to [-1, 1]
    
    The yaw error can be a simple squared error. If we are facing the wrong direction though, our lateral penalty should be 0 so we don't start walking in the wrong direction. Our yaw error should typically be more aggressive than our lateral error, as we want to be able to cut corners. 
    
    Returns: a (negative) reward
    """
            
    # yaw error, normalise so that > 1 is catastrophic
    normalised_yaw = 4 * yaw_err**2
    
    yaw_penalty = -yaw_weight * normalised_yaw
    
    return yaw_penalty
    
def speed_penalty(
    speed: float,
    opt_speed: float,
    speed_weight: float = 2.0,
) -> float:
    """
    A penalty that makes the duck run quickly
    """
    # if speed < 0:
    #     return -speed_weight*5
    # else:
    #     return -speed_weight*speed**2
    return -speed_weight * (speed - opt_speed)**2 # we could make it asymmetrical

def racing_penalty(
    progress_rem: float,
    progress_weight: float = 5.0
) -> float:
    if progress_rem < 1e-3:
        return 1000
    
    return progress_weight * (1 - progress_rem)**2

class CustomHighLevelReward(gym.Wrapper):
    """
    High level observation consists of:
        progress_rem: fraction of race left to do (range from 0-1)
        lat_err: sideways offset (metres/0.5) from lane centre (edge at +-0.52)
        yaw_err: angle angle offset from track tangent (radians / pi)
        in_washboard / in_hill: booleans to check if robot is in this environment
        lead_gap: how far behind from the leader (metres/4) (range from -1 to 1, +ve is behind)
        upright_z: tilt of the trunk (-1 if upright, 0 is sideways)
        fwd_speed: forward speed (mps/0.6), clipped at [-1, 1]
        out_of_lane: bool if out of the lane
        rival_fwd, left, dist: position of nearest rival (bad duck / other group)
        clean_fwd, left, dist: position of clean duck
        takedown_norms: takedowns: min(1, n/2)
        + more info
        
    How to incorporate all of these into racing strategies:
        death throe: if we are close to the end of the race, we can run faster and be more unbalanced, possibly scaled back if we are in the washboard or the hill
        desperation: if we are close to the end of the race and the lead gap is small but positive, we can run faster and more unbalanced
        fear (for bad ducks): if we are close to the rival and they are behind us, we run faster. if we are close to the rival and they are ahead of us, we should find a more stable pose?
        
        overtaking: we need to avoid nearby ducks by going aroud them, whilst staying in our lane
        turning corners: we should permit cutting corners while staying in our lane
        speed: we want to maximise fwd_speed up to a certain level. we should learn this fastest gait
        
    """
    
    def __init__(self, env: gym.Env[Any, Any], writer=None):
        super().__init__(env)
        self.writer: None | SummaryWriter = writer
        self.writer_step = 0
    
    def step(self, action):
        obs, _, term, trunc, info = self.env.step(action)
        
        """
        obs consists of the high-level observation (see HighLevelObs and HIGH_OBS_NAMES) for more detail. it is purely a list so we must index it by number
        
        term is a bool which tells us if our episode has terminated 
        trunc is a bool which tells us if our episode has been truncated (usually due to timeout)
        
        info contains the following extra keys:
            "lane" - the lane the duck is in (ViennaTournamentEnv)
            "status" - what policy we follow (running or not)
            "command" - the speed command given to the duck (3-tuple)
            "time_s" - how long the duck has taken so far to race
            "progress_m" - how far along the race the duck is
            "penalty_s" - the number of penalty seconds we have received
            "lane_violation_s" - the number of seconds we have received from straying from our lane
            "takedowns" - the number of takedowns we have performed
            "falls" - the number of times we have fallen
            "fallen" - if we hvae fallen right now
            "adjusted_time_s" - the adjusted time of the duck, including penalties
            "rank" - what place the duck currently is in the race
            "entries" - information about all the other ducks in the race, including all of the above
        """
                                   
        # reward = -(obs[HighLevelObs.LAT_ERR.value] - 0.52)**2 
        # reward = -0.5*(obs[HighLevelObs.YAW_ERR.value]/PI)**2 - 0.5*(obs[HighLevelObs.LAT_ERR.value]/0.52)**2 - 1*(obs[HighLevelObs.PROGRESS_REM.value])**2
        
        # TODO: THIS IS WHERE YOU EDIT THE COMPONENTS OF THE REWARD FUNCTION 
        # reward_components = {
        #     "progress_pen": racing_penalty(obs[HighLevelObs.PROGRESS_REM.value], progress_weight=0.0),
        #     "speed_pen": speed_penalty(obs[HighLevelObs.FWD_SPEED.value], 0.8, speed_weight=0.0),
        #     "lat_pen": lat_penalty(obs[HighLevelObs.LAT_ERR.value], lat_beta=0.5, lat_rect=1.0, lat_weight=0.5),
        #     "yaw_pen": yaw_penalty(obs[HighLevelObs.YAW_ERR.value], yaw_weight=0.35),
        #     "fallen_pen": (-10.0 if info["fallen"] else 0.0)
        # }
        

        """
        Reward Components:
            - speed penalty: keeps the duck as close to the optimal speed as possible
        
        
        
        """
        
        # good I think
        # reward_components = {
        #     "progress_pen": -0.4*(obs[HighLevelObs.PROGRESS_REM.value])**2,
        #     "speed_pen": -0.25*(obs[HighLevelObs.FWD_SPEED.value] - 0.3)**2,
        #     "lat_pen": -0.6*(obs[HighLevelObs.LAT_ERR.value]/0.52)**2,
        #     "yaw_pen": -1.1*(2*obs[HighLevelObs.YAW_ERR.value])**2,
        #     "fallen_pen": (-50.0 if info["fallen"] else 0.0)
        # }
        
        # good, walks fine but deviates from course a lot
        # reward_components = {
        #     "progress_pen": -0.0*(obs[HighLevelObs.PROGRESS_REM.value])**2,
        #     # "speed_pen": -0.0*(obs[HighLevelObs.FWD_SPEED.value] - 0.0)**2,
        #     "speed_pen": -5.0 if (obs[HighLevelObs.FWD_SPEED.value] < 0.0) else 0.0,
        #     "lat_pen": (-0.3*(obs[HighLevelObs.LAT_ERR.value]/0.52)**2) if (abs(obs[HighLevelObs.LAT_ERR.value]) > 0.52) else 0.0,
        #     "yaw_pen": -0.15*(2*obs[HighLevelObs.YAW_ERR.value])**2,
        #     "fallen_pen": (-150.0 if info["fallen"] else 0.5)
        # }
        
        reward_components = {
            "progress_pen": -0.0*(obs[HighLevelObs.PROGRESS_REM.value])**2,
            # "speed_pen": -0.0*(obs[HighLevelObs.FWD_SPEED.value] - 0.0)**2,
            "speed_pen": -5.0 if (obs[HighLevelObs.FWD_SPEED.value] < 0.0) else 0.0,
            "lat_pen": (-0.5*(obs[HighLevelObs.LAT_ERR.value]/0.52)**2) if (abs(obs[HighLevelObs.LAT_ERR.value]) > 0.52) else 0.0,
            "yaw_pen": -0.3*(2*obs[HighLevelObs.YAW_ERR.value])**2,
            "fallen_pen": (-150.0 if info["fallen"] else 0.5)
        }
        
        if self.writer is not None:            
            BLACKLIST = [HighLevelObs.CLEAN_DIST, HighLevelObs.CLEAN_FWD, HighLevelObs.CLEAN_LEFT, HighLevelObs.RIVAL_DIST, HighLevelObs.RIVAL_FWD, HighLevelObs.RIVAL_LEFT]
            for o in HighLevelObs:
                if o not in BLACKLIST:
                    self.writer.add_scalar(f"!Observations/{o.name}", obs[o.value], self.writer_step)
                       
            for i in ["time_s", "progress_m", "penalty_s", "lane_violation_s", "takedowns", "falls", "fallen", "adjusted_time_s", "rank"]:
                if info[i] is not None:
                    self.writer.add_scalar(f"!Observations/{i}", np.array(info[i]), self.writer_step)
                
            self.writer.add_scalars("!Rewards/all_contributions", reward_components, self.writer_step)
            
            self.writer.add_scalars("!Rewards/lateral", {
                "penalty": reward_components["lat_pen"],
                "measurement": obs[HighLevelObs.LAT_ERR.value]
            }, self.writer_step)
            
            self.writer.add_scalars("!Rewards/yaw", {
                "penalty": reward_components["yaw_pen"],
                "measurement": obs[HighLevelObs.YAW_ERR.value]
            }, self.writer_step)
            
            self.writer.add_scalars("!Rewards/progress", {
                "penalty": reward_components["progress_pen"],
                "measurement": obs[HighLevelObs.PROGRESS_REM.value]
            }, self.writer_step)
            
            self.writer_step += 1
                        
        return obs, sum(reward_components.values()), term or info["fallen"], trunc, info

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
        terrain="flat",
        scale=0.3,
        run_name=None,
        fallen_start=0.0, 
        sit_start=1.0, 
        episode_s=5.0, 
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
    low_level: str | None = None, 
    lane: str | int = "random",
    opponents: tuple = ("clean", "clean", "clean"),
    episode_timeout: float = 100.0,
    scale=(1.0, 0.2, 0.2),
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
