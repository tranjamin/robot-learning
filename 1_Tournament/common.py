"""
Common code shared between GPU and CPU training
"""

import enum
import numpy as np
import torch
import os
from dataclasses import dataclass

PI = 3.14159

class LowLevelDefaults():
    """
    The default environment parameters for the low-level task
    """
    
    TERRAIN = "vienna"
    SCALE = 0.3
    FALLEN_START = 0
    SIT_START = 0
    EPISODE_S = 0.2

class HighLevelDefaults():
    """
    The default environment parameters for the high-level task
    """
    
    LOW_LEVEL = "best_policies/best_low.onnx"
    LANE = "random"
    OPPONENTS = ("clean", "clean", "clean")
    EPISODE_TIMEOUT = 20.0
    SCALE = (1.0, 0.2, 0.2)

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
    warm_start: str = None 
    """warm starts the network from an already trained model"""

    # Algorithm specific arguments
    env_id: str = "T1/CustomLowLevel-v0"  # T1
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

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""

def low_level_reward(obs, info, writer=None, writer_step=0, prev_obs=None, prev_info=None, has_reset=None):
    """
    Our custom low-level reward
    """
    
    is_gpu = isinstance(obs, torch.Tensor)
    d_possible = prev_obs is not None and prev_info is not None and has_reset is not None
    
    if not is_gpu:
        obs = np.array([obs])
        info = {k: np.array([v]) for k,v in info.items()}
        
        if d_possible:
            prev_obs = np.array([prev_obs])
            has_reset = np.array([has_reset])
            prev_info = {k: np.array([v]) for k,v in prev_info.items()}
        
    lib = torch if is_gpu else np
    
    if d_possible:
        dobs = obs - prev_obs
        dinfo = dict()
        
        for k in info.keys():
            if prev_info.get(k) is None:
                continue
            try:
                dinfo[k] = info[k] - prev_info[k]
            except (TypeError, NotImplementedError, ValueError):
                try: 
                    if is_gpu:
                        dinfo[k] = info[k].float() - prev_info[k].float()
                    else:
                        dinfo[k] = info[k].astype(int) - prev_info[k].astype(int)
                except (TypeError, NotImplementedError, ValueError):
                    # print(f"failed to find derivative of {k}, skipping...")
                    pass
    
    
    upright = -info["upright_z"] # 1 when upright, 0 on its side
    height = info["height_m"] / 0.11 # trunk above the ground; about 0.11 m standing   
       
    on_ground = (height < 0.07 / 0.11) & (upright < 0.7)
    sitting = (height < 0.07 / 0.11) & (upright >= 0.7)
    standing = height > 0.1/0.11
    
    joint_err_mse = lib.mean(lib.square(obs[:,6:20]), -1) / 3.14**2
    joint_vel_mse = lib.mean(lib.square(obs[:,20:34]), -1) / 3.14**2
    smooth_mse = lib.mean(lib.square(obs[:,6:20] - obs[:,34:48]), -1) / 3.14**2
    
    # reward component while standing up
    reward_components = {
        "upright_pen": 1.0 * (upright/0.7)**2,
        "height_pen": 0.1 * height**2,
        "joint_optimality_pen": -0.5 * joint_err_mse,
        "joint_velocity_pen": -0.01 * joint_vel_mse,
        "torque_smoothness_pen": -0.05 * smooth_mse,
        "fallen_pen": -50*info["fallen"],
    }
    
    if writer is not None:                        
        for i in ["fallen", "falls"]:
            if info.get(i) is not None:
                writer.add_scalar(f"!Observations/{i}", info[i][0], writer_step)
            
        writer.add_scalars("!Rewards/all_contributions", {k: v[0] for k,v in reward_components.items()}, writer_step)
        
        writer.add_scalar("!Observations/upright_z", upright[0], writer_step)
        writer.add_scalar("!Observations/height_m", height[0], writer_step)
        writer.add_scalar("!Observations/on_ground", on_ground[0], writer_step)
        writer.add_scalar("!Observations/sitting", sitting[0], writer_step)
        writer.add_scalar("!Observations/standing", standing[0], writer_step)
        
        writer.add_scalars("!Rewards/upright", {
            "penalty": reward_components["upright_pen"][0],
            "measurement": upright[0]
        }, writer_step)
        
        writer.add_scalars("!Rewards/height", {
            "penalty": reward_components["height_pen"][0],
            "measurement": height[0]
        }, writer_step)
    
    if is_gpu:
        return lib.sum(lib.stack(list(reward_components.values())), 0)
    else:
        return float(sum(reward_components.values()))

def high_level_reward(obs, info, writer=None, writer_step=0, prev_obs=None, prev_info=None, has_reset=None):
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
        "fallen" - if we have fallen right now
        "adjusted_time_s" - the adjusted time of the duck, including penalties
        "rank" - what place the duck currently is in the race
        "entries" - information about all the other ducks in the race, including all of the above
        
    but in the gpu: dict_keys(['lane', 'progress_m', 'penalty_s', 'lane_violation_s', 'falls', 'fallen', 'takedowns', 'time_s', 'finished', 'all_falls', 'all_progress', 'all_finish_time', 'all_penalty', 'all_running', 'contacts', 'all_takedowns', 'all_contacts', 'd_penalty', 'd_lane', 'd_falls', 'd_progress', 'obs', 'caused_falls', 'rival_falls'])
    """
    
    is_gpu = isinstance(obs, torch.Tensor)
    d_possible = prev_obs is not None and prev_info is not None and has_reset is not None
    
    if not is_gpu:
        obs = np.array([obs])
        info = {k: np.array([v]) for k,v in info.items()}
        
        if d_possible:
            prev_obs = np.array([prev_obs])
            has_reset = np.array([has_reset])
            prev_info = {k: np.array([v]) for k,v in prev_info.items()}
        
    lib = torch if is_gpu else np
    
    if d_possible:
        dobs = obs - prev_obs
        dinfo = dict()
        
        dmask = has_reset.float() if is_gpu else has_reset.astype(np.int8)
        
        for k in info.keys():
            if prev_info.get(k) is None:
                continue
            try:
                dinfo[k] = info[k] - prev_info[k]
            except (TypeError, NotImplementedError, ValueError):
                try: 
                    if is_gpu:
                        dinfo[k] = info[k].float() - prev_info[k].float()
                    else:
                        dinfo[k] = info[k].astype(int) - prev_info[k].astype(int)
                except (TypeError, NotImplementedError, ValueError):
                    # print(f"failed to find derivative of {k}, skipping...")
                    pass
                    
    # TODO: THIS IS WHERE YOU EDIT THE COMPONENTS OF THE REWARD FUNCTION 
    reward_components = {
        
        # progress penalty: -x for every 1m remaining 
        "progress_pen": -1.0*obs[:, HighLevelObs.PROGRESS_REM.value]*13.5,
        
        # speed penalty: quartic shape around target speed 0.8, penalty of 0.4x when stationary and 0.0016x when too fast
        "speed_pen": -5.0*lib.square(lib.square(obs[:, HighLevelObs.FWD_SPEED.value] - 0.8)),
        
        # lateral penalty: -x penalty when at the boundary
        "lat_pen": -0.2*lib.square(obs[:, HighLevelObs.LAT_ERR.value]/0.52),
        
        # out of lane penalty: -x penalty per second when out of the lane
        "out_of_lane_pen": -3.0*(obs[:, HighLevelObs.OUT_OF_LANE.value]*5),
        
        # yaw penalty: -x penalty when completely perpendicular to track
        "yaw_pen": -0.6*lib.square(2*obs[:, HighLevelObs.YAW_ERR.value]),
        
        # disoriented penalty: -x penalty if more than 90deg away from track direction
        "disoriented_pen": -5*(obs[:, HighLevelObs.YAW_ERR.value] > 0.5),
        
        # coupling reward: -x additional penalty when moving at 90deg at lane boundary in the wrong direction
        # +x reward when moving at 90deg at lane boundary in the right direction 
        "coupling_reward": 2.7*(2*obs[:, HighLevelObs.YAW_ERR.value]*obs[:, HighLevelObs.LAT_ERR.value]/0.52),

        # fallen penalty: -x penalty if duck falls
        "fallen_pen": -25.0*info["fallen"],
        
        # finishing reward: +x reward if duck finishes
        "finish_reward": 100*((info["status"] == "finish") if not is_gpu else (info["finished"]))
    }
    
    """
    Rules:
        operating speed of duck is 0.48m/s (28s to finish)
        5 steps per second
        being out of the lane costs 0.2s per step
        
        net reward should be negative
        finish reward must be higher than fallen penalty, as we don't care if we fall but finish
        
    """
    
    
    if d_possible:
        pass
        # reward_components["dprogress_pen"] = -0.4*dobs[:, HighLevelObs.PROGRESS_REM.value]*dmask
    
    if writer is not None:            
        BLACKLIST = [HighLevelObs.CLEAN_DIST, HighLevelObs.CLEAN_FWD, HighLevelObs.CLEAN_LEFT, HighLevelObs.RIVAL_DIST, HighLevelObs.RIVAL_FWD, HighLevelObs.RIVAL_LEFT]
        for o in HighLevelObs:
            if o not in BLACKLIST:
                writer.add_scalar(f"!Observations/{o.name}", obs[0, o.value], writer_step)
                    
        for i in ["time_s", "progress_m", "penalty_s", "lane_violation_s", "takedowns", "falls", "fallen", "adjusted_time_s", "rank"]:
            if info.get(i) is not None:
                try:
                    writer.add_scalar(f"!Observations/{i}", float(info[i][0]), writer_step)
                except TypeError:
                    pass
            
        writer.add_scalars("!Rewards/all_contributions", {k: v[0] for k,v in reward_components.items()}, writer_step)
        
        # writer.add_scalars("!Rewards/lateral", {
        #     "penalty": lib.mean(reward_components["lat_pen"]),
        #     "measurement": obs[0, HighLevelObs.LAT_ERR.value]
        # }, writer_step)
        
        # writer.add_scalars("!Rewards/yaw", {
        #     "penalty": reward_components["yaw_pen"][0],
        #     "measurement": obs[0, HighLevelObs.YAW_ERR.value]
        # }, writer_step)
        
        # writer.add_scalars("!Rewards/progress", {
        #     "penalty": reward_components["progress_pen"][0],
        #     "measurement": obs[0, HighLevelObs.PROGRESS_REM.value]
        # }, writer_step)
        
    if is_gpu:
        return sum(reward_components.values())
    else:
        return float(sum(reward_components.values()))