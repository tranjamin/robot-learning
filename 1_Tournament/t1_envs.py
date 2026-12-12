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
import mujoco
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


# ------------------------------------------------------------------------------- logging helper (low level)
def _log_scalars(writer, tag, values, step, every=1):
    """Log a dict of scalars as `tag/key` into the run's single event file. Unlike `add_scalars`
    (one event file per key on every call, very slow), this is cheap. `every` throttles it."""
    if writer is None or step % every != 0:
        return
    for key, value in values.items():
        if value is not None:
            writer.add_scalar(f"{tag}/{key}", float(value), step)


# ------------------------------------------------------------------------------- action wrappers
class JointTargetAction(gym.ActionWrapper):
    """Low level: network output a in [-1, 1]^14 -> joint targets `scale * a` (rad, relative to the
    standing pose). The env accepts [-12, 12] rad; a small range is much easier to explore.
    `deploy_scale` tells cleanrl_ppo.py to put the same scaling into the exported low.onnx."""

    def __init__(self, env, scale=0.3, init_action=None):
        super().__init__(env)
        self.deploy_scale = np.full(14, scale, np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (14,), np.float32)
        # What a fresh network should output at first (rad); cleanrl_ppo.py puts it into the last layer's bias.
        # Only a starting point: the meaning of the action does not change.
        self.init_action = None if init_action is None else np.clip(
            np.asarray(init_action, np.float32) / self.deploy_scale, -0.9, 0.9)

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

# Sitting crouch from env_lowlevel.SIT_POSE, as an offset from the standing pose (= what obs[6:20] reads when sitting)
SIT_OFFSET = np.array([0.0, 0.09, -0.07, 1.05, -0.45, 0.15, 1.25, 0.0, 0.0, 0.0, -0.09, 0.07, -1.05, 0.45],
                      np.float32)
LOW_STAGES = ("sit", "stand", "walk", "gated")


class CustomLowLevelReward(gym.Wrapper):
    """
    Our custom low-level reward, trained as a curriculum of three stages (`stage`):

      "sit"   lying on the ground -> sitting crouch (trunk upright, ~0.065 m high, legs folded)
      "stand" sitting (or lying) -> standing (~0.11 m) and staying up, zero command
      "walk"  everything: get up from any start, then follow random walking commands

    Each stage warm-starts from the previous stage's network (cleanrl_ppo.py --init-from).

    Quantities available each step:
        upright        = clip(-info["upright_z"], 0, 1)             1 upright, 0 on its side
        height_m       = info["height_m"]                           ~0.04 lying, ~0.065 sitting, ~0.11 standing
        obs[6:20]      joint angles minus the standing pose (rad)   SIT_OFFSET when sitting
        obs[20:34]     joint velocities (rad/s)
        info["fallen"] True until upright_z < -0.8 AND height > 0.085 (WalkEnv's "got up" test)
        info["falls"]  number of falls so far
        info["command"], info["vel_body"], info["yaw_rate"]  walking command and what the duck did
    """

    def __init__(self, env: gym.Env[Any, Any], stage: str = "walk", writer=None, log_every: int = 1, version: int = 4):
        super().__init__(env)
        self.version = version
        if stage not in LOW_STAGES:
            raise ValueError(f"stage must be one of {LOW_STAGES}")
        self.stage = stage
        self.writer: None | SummaryWriter = writer
        self.writer_step = 0
        self.log_every = log_every
        self.prev_action = None                                   # last network output, for the action-rate penalty
        self.prev_falls = 0

    def reset(self, **kwargs):
        self.prev_action = None
        self.prev_falls = 0
        return super().reset(**kwargs)

    def close(self):
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
            self.writer = None
        return super().close()

    def step(self, action):
        obs, _, term, trunc, info = self.env.step(action)

        # ---------------------------------------------------------------- measurements
        upright = float(np.clip(-info["upright_z"], 0.0, 1.0))   # 1 when upright, 0 on its side
        height_m = float(info["height_m"])
        joints = np.asarray(obs[6:20], np.float32)               # joint angles - standing pose (rad)

        # 0 -> 1 as the trunk rises from lying (0.04 m) to sitting height (0.065 m)
        sit_height = float(np.clip((height_m - 0.04) / (0.065 - 0.04), 0.0, 1.0))
        # 0 -> 1 as the trunk rises from lying (0.04 m) to standing height (0.10 m)
        stand_height = float(np.clip((height_m - 0.04) / (0.10 - 0.04), 0.0, 1.0))
        # legs/neck close to the sitting crouch / to the standing pose (1 = exact)
        sit_pose = float(np.exp(-np.mean(np.square(joints - SIT_OFFSET)) / 0.15))
        stand_pose = float(np.exp(-np.mean(np.square(joints)) / 0.05))
        # legs only, wide: pays for every bit of unfolding (crouch ~0.38 -> 0.22, hand-over 0.14 -> 0.57, walking 0.03 -> 0.9)
        leg_err = float(np.mean(np.square(joints[LEG_JOINTS])))
        legs_straight = float(np.exp(-leg_err / 0.25))
        handover = walker_weight(np.asarray(obs, np.float32))    # 1 = base_walker would take over here
        sitting = float(upright > 0.9 and height_m > 0.055)        # in (or above) the sitting crouch
        # face down on the belly (gravity points along the trunk's +x): the duck pushes up from the belly,
        # so on the ground, belly-down is the way up from the back or the side. 0 on the back or upright.
        belly = float(np.clip(obs[3], 0.0, 1.0)) * float(height_m < 0.07)
        # 0 upside down, 0.5 on its side, 1 upright: unlike `upright` (clipped at 0), rolling off the back pays
        roll = float((1.0 - float(info["upright_z"])) / 2.0)
        # graded sitting: grows smoothly as the trunk turns upright (0.5 -> 0.95) and rises (0.045 -> 0.06 m)
        sit_grade = (float(np.clip((upright - 0.5) / 0.45, 0.0, 1.0)) ** 2
                     * float(np.clip((height_m - 0.045) / 0.015, 0.0, 1.0)))
        head_score = float(np.exp(-((joints[5] / 0.5) ** 2 + (joints[6] / 0.5) ** 2)))   # neck/head at standing angle

        up = float(not info["fallen"])                             # standing (WalkEnv's test)
        down = 1.0 - up
        new_fall = info["falls"] > self.prev_falls
        self.prev_falls = info["falls"]

        cmd = np.asarray(info["command"], dtype=np.float64)
        v_body = np.asarray(info["vel_body"], dtype=np.float64)
        err_xy = float(np.sum((v_body[:2] - cmd[:2]) ** 2))
        err_wz = (float(info["yaw_rate"]) - cmd[2]) ** 2
        track_wide = float(np.exp(-err_xy / 0.25))                 # pays already for partly moving the right way
        track_fine = float(np.exp(-err_xy / 0.02))                 # pays for getting the speed right
        track_wz = float(np.exp(-err_wz / 0.5))

        joint_vel = float(np.mean(np.square(obs[20:34])) / PI ** 2)
        a = np.clip(np.asarray(action, np.float32), -1.0, 1.0)
        action_rate = 0.0 if self.prev_action is None else float(np.mean(np.square(a - self.prev_action)))
        self.prev_action = a
        smooth_on = float(height_m > 0.07)                         # only once the trunk is off the ground

        # ---------------------------------------------------------------- reward per stage
        # TODO: THIS IS WHERE YOU EDIT THE COMPONENTS OF THE REWARD FUNCTION
        if self.stage == "sit":
            # lying -> sitting: turn the trunk upright, fold the legs under, lift to sitting height, hold it
            reward_components = {
                "roll": 2.0 * roll ** 2,                         # upside down 0 -> side 0.5 -> upright 2.0
                "belly": 1.0 * belly,                            # back/side -> belly (from where it pushes up)
                "sit_height": 1.5 * upright * sit_height,
                "sit_pose": 1.0 * upright * sit_pose,
                "sit_grade": 3.0 * sit_grade,                    # partial credit on the way into the sit
                "sitting_bonus": 2.0 * sitting,
                "velocity_penalty": -0.2 * sitting * joint_vel,          # once sitting, hold still
                "smoothness_penalty": -0.5 * sitting * action_rate,
            }
        elif self.stage == "stand":
            # sitting -> standing. v2: no sitting bonus (it paid for staying seated), a steep height reward
            # over the last part of the climb (sitting 0.065 m -> standing 0.085 m), and only a small fall
            # penalty, so a failed attempt (up for a moment, then down) is not worse than not trying.
            # Being up still pays clearly more than the best "down" reward (max down 0.5+0.5+3+1 = 5 < up >= 5.5).
            # v3: + unfold the legs (v2 stood up in a deep crouch, leg_err ~0.38, so base_walker never took over)
            rise = float(np.clip((height_m - 0.06) / (0.09 - 0.06), 0.0, 1.0))
            reward_components = {
                "upright": 0.5 * down * roll ** 2,                 # rolling off the back pays too
                "belly": 0.5 * down * belly,
                "rise": 3.0 * down * upright * rise,               # push up out of the sit
                "legs_straight": 3.0 * upright * stand_height * legs_straight,   # unfold the legs toward standing
                "handover": 3.0 * up * handover,                  # upright with straight legs: base_walker can walk
                "alive": 5.0 * up,
                "head_reward": 0.5 * up * head_score,
                "fall_penalty": -3.0 * float(new_fall),
                "velocity_penalty": -0.5 * smooth_on * joint_vel,
                "smoothness_penalty": -1.0 * smooth_on * action_rate,
            }
            # v1 (stalled at ~0.2 success, never stood up from sitting): upright 0.5*roll^2, belly 0.5,
            #   sit_bonus 1*sitting, stand_height 1.5*upright*stand_height, stand_pose 1, alive 5, head 0.5, fall -20
        else:  # "walk"
            # get up as in "stand", then follow the walking command. The alive bonus is small so that
            # standing still while told to walk is clearly worse than walking.
            reward_components = {
                "upright": 0.5 * down * roll ** 2,                 # rolling off the back pays too
                "belly": 0.5 * down * belly,
                "sit_bonus": 0.5 * down * sitting,
                "stand_height": 1.0 * down * upright * stand_height,
                "alive": 1.5 * up,
                "track_wide": 2.0 * up * track_wide,
                "track_fine": 1.5 * up * track_fine,
                "track_wz": 1.0 * up * track_wz,
                "head_reward": 0.3 * up * head_score,
                "fall_penalty": -10.0 * float(new_fall),
                "velocity_penalty": -0.3 * smooth_on * joint_vel,
                "smoothness_penalty": -0.5 * smooth_on * action_rate,
            }
            if self.stage == "gated":
                # learned switch to base_walker (GatedWalkerAction): pay for handing over while up. v1 without
                # this never turned the switch on: it stood in its own crouch and did not walk.
                reward_components["use_walker"] = 2.0 * up * float(info.get("walker_weight", 0.0))
                if self.version >= 5 and a.shape[0] >= 29:
                    # v5 (course polish, residual on base_walker): staying up on the course terrain is what the
                    # race needs, so falls cost twice as much and being up pays more; keep the trunk level and
                    # the correction on base_walker small (it should only fix what base_walker gets wrong).
                    reward_components["alive"] = 2.5 * up
                    reward_components["fall_penalty"] = -20.0 * float(new_fall)
                    reward_components["tilt_penalty"] = -2.0 * up * (1.0 - upright)
                    reward_components["residual_penalty"] = -0.5 * float(np.mean(np.square(a[15:29])))

        # Earlier versions, for the record:
        # v1 (get-up only, zero command, all starts on the ground; never got up):
        #   upright 3*upright, height 6*height_score, standing 6*upright^2*height_score, head 2*head_score,
        #   velocity -0.5*joint_vel, smoothness -1*action_rate, recovered +2
        # v2 (one stage, random commands; learned to stand still, never got up or walked):
        #   down: 0.5*upright + 1*upright*height_score; up: alive 2 + 2*exp(-err_xy/0.05) + 1*exp(-err_wz/0.25)
        #   + 0.3*head; fall -20; velocity -0.5; smoothness -1

        if self.writer is not None:
            _log_scalars(self.writer, "!Rewards/all_contributions", reward_components,
                         self.writer_step, self.log_every)
            _log_scalars(self.writer, "!Observations", {
                "height_m": height_m, "upright": upright, "roll": roll, "sit_grade": sit_grade, "up": up, "sitting": sitting,
                "sit_pose": sit_pose, "stand_pose": stand_pose, "falls": info.get("falls"),
            }, self.writer_step, self.log_every)
            _log_scalars(self.writer, "!Rewards/tracking", {
                "track_wide": track_wide, "track_fine": track_fine, "track_wz": track_wz,
                "cmd_vx": cmd[0], "vx": v_body[0], "cmd_wz": cmd[2], "wz": info["yaw_rate"],
            }, self.writer_step, self.log_every)
        self.writer_step += 1

        info["stage_success"] = sitting if self.stage == "sit" else up
        return obs, float(sum(reward_components.values())), term, trunc, info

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

LANE_EDGE_OBS = 0.52      # lat_err observation (metres / 0.5) at the lane edge (0.26 m)
HIGH_LOG_EVERY = 10       # high-level steps between TensorBoard points
HIGH_LOGGED_OBS = ("PROGRESS_REM", "LAT_ERR", "YAW_ERR", "UPRIGHT_Z", "FWD_SPEED", "OUT_OF_LANE", "LEAD_GAP")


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
    
    def __init__(self, env: gym.Env[Any, Any], writer=None, version=4):
        super().__init__(env)
        self.version = version     # 4 = lane first (T1/CustomHighLevel-v0); 5 = + speed and lane accuracy
        self.writer: None | SummaryWriter = writer
        self.writer_step = 0
        self.prev_falls = 0
        self.prev_progress = 0.0
        self.prev_lat = 0.0
        self.prev_contact_pen = 0.0
        self.prev_action = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.prev_action = None
        self.prev_falls = 0
        self.prev_contact_pen = 0.0
        self.prev_progress = 0.0
        self.prev_lat = abs(float(obs[HighLevelObs.LAT_ERR.value])) / LANE_EDGE_OBS
        return obs, info
    
    def step(self, action):
        obs, _, term, trunc, info = self.env.step(action)
        new_falls = int(info["falls"]) - self.prev_falls   # falls that started this step
        self.prev_falls = int(info["falls"])
        a = np.clip(np.asarray(action, np.float32), -1.0, 1.0)    # network output (before CommandAction's scale)
        action_jerk = 0.0 if self.prev_action is None else float(np.sum(np.square(a - self.prev_action)))
        self.prev_action = a
        d_progress = float(info["progress_m"]) - self.prev_progress   # metres gained along the lane this step
        self.prev_progress = float(info["progress_m"])
        lat = abs(float(obs[HighLevelObs.LAT_ERR.value])) / LANE_EDGE_OBS   # 0 on the lane centre line, 1 at the lane edge
        d_lat = self.prev_lat - lat                                          # > 0 when moving back toward the line
        self.prev_lat = lat
        # race penalty seconds that are not the lane clock: contacts with ducks/buildings (+ takedowns we caused)
        contact_pen = float(info["penalty_s"]) - float(info["lane_violation_s"])
        d_contact = max(0.0, contact_pen - self.prev_contact_pen)
        self.prev_contact_pen = contact_pen
        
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
        
        # v2 (warm start from high_saved.onnx): follow the lane centre line, steer back when off it, keep moving.
        #   v1 had no progress reward (+0.5 per step alive paid for a slow race) and a lane penalty only past the
        #   edge: out of lane 283 s over 12 scrimmage heats, every lane-0 heat timed out.
        yaw = float(obs[HighLevelObs.YAW_ERR.value])
        reward_components = {
            # v3: LANE FIRST (goal: in lane >= 90 % of the race). v2 weights: centre_line -1, return_to_line 5,
            #   out_of_lane -2, no in-lane bonus. Lane terms now clearly outweigh progress (~ +1 per step), so
            #   leaving the lane never pays, but the in-lane bonus only pays while moving forward (no standing still).
            "progress": 20.0 * d_progress,                    # ~ +1 per step at the reference ducks' pace
            "centre_line": -2.0 * min(lat, 2.0) ** 2,         # 0 on the line, -2 at the lane edge, capped at -8
            "return_to_line": 10.0 * d_lat,                   # paid for closing in on the line (potential-based)
            "out_of_lane": -4.0 * float(obs[HighLevelObs.OUT_OF_LANE.value]),   # the race's own lane clock
            "in_lane": 0.5 * float(obs[HighLevelObs.OUT_OF_LANE.value] < 0.5) * float(d_progress > 0.0),
            "yaw_pen": -0.3 * (2 * yaw) ** 2,                 # face along the track (mild: room to angle back)
            "time": -0.2,                                     # every step costs: finish sooner
            # no reset on a fall: the low policy (low.onnx) gets the duck up and the race goes on, as in the race.
            # v3: -3 per step down (was -1) and -20 per fall (was -50). v2 got good (iters 80-120: down 0.7 % of
            #   the time, 0.14 falls per race) and then learned commands that tip the walker over: down 45 %,
            #   3.5 falls per race, return -500 -> -2800. The one-off -50 was mostly lost to PPO's reward clip
            #   (normalised reward clipped at +-10); a per-step cost while lying down cannot be clipped away.
            # v4: -30 per fall / -5 per step down (v3: -20 / -3). v3 on the fixed race code: down 11 % of the time
            #   in iterations 0-100, then 30-32 %; 3.5 falls per race in the last quarter, lane penalty at its cap.
            "fallen_pen": -30.0 * new_falls - (5.0 if info["fallen"] else 0.0),
            # v4: low.onnx was trained on forward commands up to 0.8 m/s; the race action allows 1.5 m/s. v3's best
            #   policy commanded > 0.8 m/s 6 % of the time (high_saved: 2 %). Price commands above 0.6 m/s.
            "fast_cmd": -10.0 * max(0.0, float(info["command"][0]) - 0.6) ** 2,
            # v3: jerky commands (sudden speed / turn changes) tip the low-level walker over
            "smooth_cmd": -1.0 * action_jerk,                 # v4: -1.0 (v3: -0.5)
            "finish": 50.0 if info["status"] == "finish" else 0.0,
            # v3 (stage 2, BAD ducks): every penalty second from bumping into ducks costs; dodging pays
            "contact_pen": -2.0 * d_contact,
        }
        if self.version >= 5:
            # v5 (fine-tune from the v4 best, T1/CustomHighLevelSpeed-v0): SPEED + LANE ACCURACY.
            #   v4 best: 87 % in lane (lane 0 only 60 %), 26/48 points; it walks slower than the reference ducks.
            #   More pay per metre and per second saved, a bit more room on the speed command (low.onnx was
            #   trained up to 0.8 m/s), and a steeper centre-line penalty so the extra speed is not bought by
            #   cutting out of the lane. Fall / jerk penalties stay as in v4.
            reward_components["progress"] = 30.0 * d_progress                                   # v4: 20
            reward_components["time"] = -0.4                                                    # v4: -0.2
            reward_components["fast_cmd"] = -10.0 * max(0.0, float(info["command"][0]) - 0.7) ** 2   # v4: above 0.6
            reward_components["centre_line"] = -3.0 * min(lat, 2.0) ** 2                        # v4: -2
            reward_components["out_of_lane"] = -6.0 * float(obs[HighLevelObs.OUT_OF_LANE.value])     # v4: -4
        if self.version >= 6:
            # v6 (T1/CustomHighLevelBadSpeed-v0, against BAD ducks): v5 + contacts with ducks/buildings cost 3x,
            #   so the policy learns to steer around the BAD ducks instead of walking into them.
            reward_components["contact_pen"] = -6.0 * d_contact                                 # v4/v5: -2
        
        if self.writer is not None:
            _log_scalars(self.writer, "!Rewards/all_contributions", reward_components, self.writer_step, HIGH_LOG_EVERY)
            _log_scalars(self.writer, "!Observations", {
                **{o.name: obs[o.value] for o in HighLevelObs if o.name in HIGH_LOGGED_OBS},
                **{i: info[i] for i in ["time_s", "progress_m", "penalty_s", "lane_violation_s", "takedowns",
                                         "falls", "fallen", "adjusted_time_s", "rank"]},
            }, self.writer_step, HIGH_LOG_EVERY)
        self.writer_step += 1
                        
        return obs, sum(reward_components.values()), term, trunc, info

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

class TiltedStart(gym.Wrapper):
    """With probability `prob`, start in the sitting crouch but tipped `tilt_deg` degrees away from upright
    (random direction) instead of WalkEnv's own start. A reverse curriculum for getting up: the duck first
    learns to catch itself and get back into the sit from small tilts, while the other episodes (WalkEnv's
    fully fallen / sitting starts) keep the whole roll from the back in the mix."""

    def __init__(self, env, prob=0.0, tilt_deg=(15.0, 60.0)):
        super().__init__(env)
        self.prob, self.tilt_deg = float(prob), tuple(tilt_deg)
        self.rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed + 12345)
        w = self.env.unwrapped
        if self.prob <= 0.0 or self.rng.random() >= self.prob:
            return self.env.reset(seed=seed, options=options)
        obs, info = self.env.reset(seed=seed, options={**(options or {}), "start": "sit"})
        m, d, adr = w._model, w._sim.data, w._adr
        tilt = np.radians(float(self.rng.uniform(*self.tilt_deg)))
        axis = float(self.rng.uniform(0.0, 2.0 * np.pi))
        q_tilt = np.array([np.cos(tilt / 2), np.sin(tilt / 2) * np.cos(axis), np.sin(tilt / 2) * np.sin(axis), 0.0])
        q = np.empty(4)
        mujoco.mju_mulQuat(q, q_tilt, d.qpos[adr.free + 3: adr.free + 7].copy())   # tilt in the world frame
        d.qpos[adr.free + 3: adr.free + 7] = q
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        root = int(m.body_rootid[adr.trunk])
        min_z = min(float(d.geom_xpos[g, 2]) for g in range(m.ngeom)
                    if int(m.body_rootid[m.geom_bodyid[g]]) == root and (m.geom_contype[g] or m.geom_conaffinity[g]))
        d.qpos[adr.free + 2] += (w._ground_below() if w.terrain == "vienna" else 0.0) + 0.003 - min_z
        mujoco.mj_forward(m, d)
        duck = w._sim.ducks[0]
        duck.prev_qvel = d.qvel[adr.dof].copy()
        w._was_fallen, w._tipped = True, 0
        return w._obs(), {**info, "start": "tilted_sit"}


# ------------------------------------------------------------------------------- get-up net + base_walker
LEG_JOINTS = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]
GATE_UPRIGHT, GATE_UPRIGHT_T = 0.88, 0.015    # -gravity_z: 1 upright; base_walker walks at >= 0.997
GATE_LEGS, GATE_LEGS_T = 0.14, 0.012          # mean squared leg-joint offset: walking <= 0.08, sitting 0.265


def walker_weight(obs):
    """How much base_walker drives (0..1), from the observation alone: trunk upright AND legs near the
    standing pose. 0 while lying or sitting (the get-up net drives), ~1 while standing or walking.
    Works on numpy (one obs) and on torch (a batch)."""
    if isinstance(obs, np.ndarray):
        up = 1.0 / (1.0 + np.exp(np.clip(-((-obs[5]) - GATE_UPRIGHT) / GATE_UPRIGHT_T, -50, 50)))
        legs = 1.0 / (1.0 + np.exp(np.clip(-(GATE_LEGS - np.mean(np.square(obs[6:20][LEG_JOINTS]))) / GATE_LEGS_T, -50, 50)))
        return float(up * legs)
    import torch
    up = torch.sigmoid(((-obs[:, 5:6]) - GATE_UPRIGHT) / GATE_UPRIGHT_T)
    legs = torch.sigmoid((GATE_LEGS - obs[:, 6:20][:, LEG_JOINTS].pow(2).mean(1, keepdim=True)) / GATE_LEGS_T)
    return up * legs


GATE_INIT = 0.5      # starting value of the switch output: switch_weight(0.5) = 1 -> base_walker drives once upright


HANDOVER_UPRIGHT, HANDOVER_UPRIGHT_T = 0.70, 0.015   # base_walker only once the trunk is this upright (-gravity_z)


def upright_gate(obs):
    """0 while the trunk is tipped over (lying), 1 once -gravity_z > 0.70. numpy (one obs) or torch (batch)."""
    if isinstance(obs, np.ndarray):
        return float(1.0 / (1.0 + np.exp(np.clip(-((-obs[5]) - HANDOVER_UPRIGHT) / HANDOVER_UPRIGHT_T, -50, 50))))
    import torch
    return torch.sigmoid(((-obs[:, 5:6]) - HANDOVER_UPRIGHT) / HANDOVER_UPRIGHT_T)


def switch_weight(a14):
    """Learned switch: network output a14 in [-1, 1] -> base_walker share w in [0, 1].
    w = 0 for a14 <= -1/3, 1 for a14 >= 1/3, linear in between. Works on numpy and torch."""
    if isinstance(a14, np.ndarray) or np.isscalar(a14):
        return float(np.clip(1.5 * float(a14) + 0.5, 0.0, 1.0))
    import torch
    return torch.clamp(1.5 * a14 + 0.5, 0.0, 1.0)


class GatedWalkerAction(gym.Wrapper):
    """Low level = our get-up network + the shipped base_walker, mixed by a LEARNED switch.
    The network has 15 outputs a in [-1, 1]: a[0:14] are its own joint targets (x scale), a[14] is the switch:
        w = upright_gate(obs) * switch_weight(a[14])  (0 = our network drives, 1 = base_walker drives)
    The switch starts ON (GATE_INIT), so base_walker takes over as soon as the trunk is upright; the network
    learns to veto that where base_walker would fall (e.g. still sitting). v2 started OFF and never learned
    to turn it on (a half-on mix with our crouch falls, so exploring it did not pay).
        joint targets = w * base_walker(obs) + (1 - w) * scale * a[0:14]
    PPO trains the network (joint targets AND switch); base_walker stays frozen. The network learns when to
    hand over: only base_walker walks, so handing over once up pays (command tracking), handing over while
    still down makes it fall. `make_deployed` builds the same mix as one torch module for low.onnx."""

    def __init__(self, env, scale=3.0, walker_path="checkpoints/base_walker.onnx", residual=0.0):
        super().__init__(env)
        import onnxruntime as ort
        self.walker_path = walker_path
        self._walker = ort.InferenceSession(walker_path, providers=["CPUExecutionProvider"])
        self._walker_in = self._walker.get_inputs()[0].name
        self.scale = float(scale)
        # v5 (course polish): residual > 0 adds 14 more outputs a[15:29], a learned correction on top of
        # base_walker's joint targets while it drives: walk + residual * a[15:29] (rad). A 15-output net is
        # expanded with these outputs starting at ~0 (extra_output_bias 0, weights x0.1), so it starts as before.
        self.residual = float(residual)
        n_out = 29 if self.residual > 0 else 15
        self.action_space = gym.spaces.Box(-1.0, 1.0, (n_out,), np.float32)
        self.init_action = None
        self.extra_output_bias = {14: GATE_INIT}     # cleanrl_ppo.py: start value of outputs a 14-output net lacks
        if self.residual > 0:
            self.extra_output_bias.update({i: 0.0 for i in range(15, 29)})
        self._obs = None

    def reset(self, **kwargs):
        self._obs, info = self.env.reset(**kwargs)
        return self._obs, info

    def step(self, a):
        a = np.clip(np.asarray(a, np.float32), -1.0, 1.0)
        o = self._obs.astype(np.float32)
        w = upright_gate(o) * switch_weight(a[14])
        walk = self._walker.run(None, {self._walker_in: o[None]})[0].reshape(-1) if w > 0.0 else 0.0
        if self.residual > 0:
            walk = walk + self.residual * a[15:29]
        target = w * walk + (1.0 - w) * self.scale * a[:14]
        self._obs, r, term, trunc, info = self.env.step(target)
        info["walker_weight"] = w
        return self._obs, r, term, trunc, info

    def make_deployed(self, core):
        """core: obs (B, 61) -> network output (B, 15) in [-1, 1] (cleanrl's normaliser + actor mean + clip)."""
        import torch
        from walker_net import WalkerMLP
        walker = WalkerMLP.from_onnx(self.walker_path).eval()
        scale = self.scale
        residual = self.residual

        class GatedLow(torch.nn.Module):
            act_dim = 14

            def __init__(self):
                super().__init__()
                self.core, self.walker = core, walker

            def forward(self, obs):
                a = self.core(obs)
                w = upright_gate(obs) * switch_weight(a[:, 14:15])
                walk = self.walker(obs)
                if residual > 0:
                    walk = walk + residual * a[:, 15:29]
                return torch.clamp(w * walk + (1.0 - w) * scale * a[:, :14], -12.0, 12.0)

        return GatedLow()


# Starts and commands of each curriculum stage (lying / sitting / standing mix; walking commands or not)
LOW_STAGE_SETTINGS = {
    # sit: 40 % tilted sitting (TiltedStart), then of the rest 2/3 lying and 1/3 sitting = 40 % lying, 20 % sitting
    "sit":   dict(fallen_start=0.667, sit_start=1.0, episode_s=8.0, fixed_command=(0.0, 0.0, 0.0), tilted_start=0.4),
    "stand": dict(fallen_start=0.25, sit_start=0.8, episode_s=8.0, fixed_command=(0.0, 0.0, 0.0)),  # 25 lying / 60 sit / 15 stand
    "walk":  dict(fallen_start=0.2, sit_start=0.25, episode_s=10.0, fixed_command=None),          # 20 lying / 20 sit / 60 stand
    # get-up net + base_walker (GatedWalkerAction): mostly falls, so the get-up and the hand-over are practised
    "gated": dict(fallen_start=0.4, sit_start=0.35, episode_s=10.0, fixed_command=None),          # 40 lying / 21 sit / 39 stand
}


def make_custom_lowlevel_task(
        render_mode=None,
        terrain="flat",
        scale=3.0,
        run_name=None,
        stage="walk",
        log_every=50,
        cmd_vx=(-0.2, 0.8),
        cmd_vy=(-0.2, 0.2),
        cmd_wz=(-1.2, 1.2),
        residual=0.0,
        reward_version=4,
        **overrides,
    ):
    """Custom low-level task for one curriculum `stage` ("sit", "stand" or "walk"; see CustomLowLevelReward).
    Starts / episode length / command come from LOW_STAGE_SETTINGS[stage]; any of them can be overridden
    (e.g. fixed_command=(0.3, 0, 0) to watch one command). Walking commands are drawn every 2-5 s
    within cmd_vx / cmd_vy / cmd_wz (15 % "stand still"). Logs to runs/<run_name> every `log_every` steps."""

    settings = {**LOW_STAGE_SETTINGS[stage], **overrides}
    tilted_start = settings.pop("tilted_start", 0.0)          # probability of a half-rolled start (TiltedStart)
    tilt_deg = settings.pop("tilt_deg", (15.0, 60.0))
    env = WalkEnv(
        terrain=terrain,
        render_mode=render_mode,
        cmd_vx=cmd_vx, cmd_vy=cmd_vy, cmd_wz=cmd_wz,
        **settings,
    )
    env = TiltedStart(env, prob=tilted_start, tilt_deg=tilt_deg)
    writer = SummaryWriter(f"runs/{run_name}") if run_name else None
    init_action = SIT_OFFSET if stage == "sit" else None     # a fresh network starts by holding the sit
    if stage == "gated":
        return CustomLowLevelReward(GatedWalkerAction(env, scale=scale, residual=residual), stage="gated",
                                    writer=writer, log_every=log_every, version=reward_version)
    return CustomLowLevelReward(JointTargetAction(env, scale=scale, init_action=init_action), stage=stage,
                                writer=writer, log_every=log_every)

def make_custom_highlevel_task(
    render_mode: str | None = None, 
    low_level: str | None = "low.onnx", 
    lane: str | int = "random",
    opponents: tuple = ("clean", "clean", "clean"),
    episode_timeout: float = 100.0,
    scale=(1.0, 0.2, 0.4),   # wz up to 1.0 rad/s: the hand-tuned lane follower (BC teacher) needs it. (1.0, 0.4, 0.5) with a warm start from high_saved overshot
    run_name=None,
    lane_weights=None,      # e.g. (0.4, 0.2, 0.2, 0.2): more lane-0 races (only with lane="random")
    reward_version=4,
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
    
    env = CommandAction(
            ViennaTournamentEnv(
                lane=lane,
                low_level=low_level,
                opponents=opponents,
                render_mode=render_mode,
                max_episode_s=episode_timeout
            ), scale=scale
        )
    if lane_weights is not None and lane == "random":
        env = LaneSampler(env, lane_weights)
    return CustomHighLevelReward(env, writer=(SummaryWriter(f"runs/{run_name}") if run_name else None),
                                 version=reward_version)


class LaneSampler(gym.Wrapper):
    """Draws the start lane at every reset with the given weights (e.g. more lane-0 races, the weakest lane)."""

    def __init__(self, env, weights):
        super().__init__(env)
        w = np.asarray(weights, np.float64)
        self.p = w / w.sum()
        self.rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = dict(options or {})
        options.setdefault("lane", int(self.rng.choice(len(self.p), p=self.p)))
        return self.env.reset(seed=seed, options=options)

gym.register("T1/LowStand-v0", entry_point=make_low_stand)                          # 250 steps (5 s)
gym.register("T1/HighForward-v0", entry_point=make_high_forward)                     # 60 steps (12 s)

gym.register("T1/CustomLowLevel-v0", entry_point=make_custom_lowlevel_task)              # = stage "walk" (the full task)
gym.register("T1/LowSit-v0", entry_point=make_custom_lowlevel_task, kwargs={"stage": "sit"})      # curriculum 1
gym.register("T1/LowSitStand-v0", entry_point=make_custom_lowlevel_task, kwargs={"stage": "stand"})  # curriculum 2
gym.register("T1/LowWalk-v0", entry_point=make_custom_lowlevel_task, kwargs={"stage": "walk"})     # (walking from scratch)
gym.register("T1/LowGated-v0", entry_point=make_custom_lowlevel_task, kwargs={"stage": "gated"})   # curriculum 3: + base_walker
gym.register("T1/LowGatedCourse-v0", entry_point=make_custom_lowlevel_task,                         # curriculum 4: stage 3
             kwargs={"stage": "gated", "terrain": "vienna"})                                            # on the race course
# curriculum 5 (polish): course + residual correction on base_walker, more standing starts, longer episodes, reward v5
gym.register("T1/LowGatedCourseRes-v0", entry_point=make_custom_lowlevel_task,
             kwargs={"stage": "gated", "terrain": "vienna", "residual": 0.25, "reward_version": 5,
                     "fallen_start": 0.2, "sit_start": 0.25, "episode_s": 20.0})
# for watching an exported low.onnx (joint targets in rad, as in the race): scale 12 = the env's full +-12 rad range,
# so watch.py's "divide by deploy_scale" and the wrapper's "x scale" cancel exactly. Walk-stage starts and commands.
gym.register("T1/LowWatch-v0", entry_point=make_custom_lowlevel_task, kwargs={"stage": "walk", "scale": 12.0})
gym.register("T1/CustomHighLevel-v0", entry_point=make_custom_highlevel_task)
gym.register("T1/CustomHighLevelSpeed-v0", entry_point=make_custom_highlevel_task,   # v5: speed + lane accuracy
             kwargs={"reward_version": 5, "lane_weights": (0.4, 0.2, 0.2, 0.2)})
# stage 2: the same task, but two kinds of BAD ducks that hunt the learner (bad3 twice: lanes are random)
gym.register("T1/CustomHighLevelBad-v0", entry_point=make_custom_highlevel_task,
             kwargs={"opponents": ("bad3", "bad4", "bad3")})
# v6: speed + lane accuracy + avoid BAD ducks (CLEAN + 2 BAD as in eval_high.py), with the polished best low level
gym.register("T1/CustomHighLevelBadSpeed-v0", entry_point=make_custom_highlevel_task,
             kwargs={"opponents": ("clean", "bad3", "bad4"), "reward_version": 6,
                     "lane_weights": (0.4, 0.2, 0.2, 0.2), "low_level": "best_policies/best_low.onnx"})

NAMES = {
    "T1/LowStand-v0": (LOW_OBS_NAMES, LOW_ACTION_NAMES),
    "T1/HighForward-v0": (DRILL_OBS_NAMES, HIGH_ACTION_NAMES),
    "T1/CustomLowLevel-v0": (LOW_OBS_NAMES, LOW_ACTION_NAMES),
    "T1/LowSit-v0": (LOW_OBS_NAMES, LOW_ACTION_NAMES),
    "T1/LowSitStand-v0": (LOW_OBS_NAMES, LOW_ACTION_NAMES),
    "T1/LowWalk-v0": (LOW_OBS_NAMES, LOW_ACTION_NAMES),
    "T1/LowGated-v0": (LOW_OBS_NAMES, LOW_ACTION_NAMES),
    "T1/LowGatedCourse-v0": (LOW_OBS_NAMES, LOW_ACTION_NAMES),
    "T1/LowGatedCourseRes-v0": (LOW_OBS_NAMES, LOW_ACTION_NAMES),
    "T1/LowWatch-v0": (LOW_OBS_NAMES, LOW_ACTION_NAMES),
    "T1/CustomHighLevel-v0": (HIGH_OBS_NAMES, HIGH_ACTION_NAMES),
    "T1/CustomHighLevelBad-v0": (HIGH_OBS_NAMES, HIGH_ACTION_NAMES),
    "T1/CustomHighLevelSpeed-v0": (HIGH_OBS_NAMES, HIGH_ACTION_NAMES),
    "T1/CustomHighLevelBadSpeed-v0": (HIGH_OBS_NAMES, HIGH_ACTION_NAMES),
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