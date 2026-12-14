import enum
import numpy as np
import torch

PI = 3.14159

class LowLevelDefaults():
    TERRAIN = "vienna"
    SCALE = 0.3
    FALLEN_START = 0
    SIT_START = 0
    EPISODE_S = 0.2

class HighLevelDefaults():
    LOW_LEVEL = None
    LANE = "random"
    OPPONENTS = ("clean", "clean", "clean")
    EPISODE_TIMEOUT = 100.0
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
def low_level_reward(obs, info, writer=None, writer_step=0):
    is_gpu = type(obs) is torch.Tensor
    
    if not is_gpu:
        obs = np.array([obs])
    
    lib = torch if is_gpu else np
    
    upright = -info["upright_z"] # 1 when upright, 0 on its side
    height = info["height_m"] / 0.11 # trunk above the ground; about 0.11 m standing   
       
    on_ground = (height < 0.07 / 0.11) & (upright < 0.7)
    sitting = (height < 0.07 / 0.11) & (upright >= 0.7)
    standing = height > 0.1/0.11
    
    joint_err_mse = lib.mean(lib.square(obs[:,6:20]), -1) / 3.14**2
    joint_vel_mse = lib.mean(lib.square(obs[:,20:34]), -1) / 3.14**2
    smooth_mse = lib.mean(lib.square(obs[:,6:20] - obs[:,34:48]), -1) / 3.14**2
    
    # sitting policy
    # TODO: THIS IS WHERE YOU EDIT THE COMPONENTS OF THE REWARD FUNCTION 
    # reward_components = {
    #     "upright_pen": 0.3 * upright**2,
    #     "height_pen": (0.5 * height) if upright >= 0.7 else 0.0,
    #     "joint_optimality_pen": (-1.5 * joint_err_mse) if standing else 0.0,
    #     "joint_velocity_pen": (-0.15 * joint_vel_mse) if standing else 0.0,
    #     "torque_smoothness_pen": 0.02 * smooth_mse
    # }
    
    standing = True

    
    # reward component while standing up
    reward_components = {
        "upright_pen": 1.0 * (upright/0.7)**2,
        "height_pen": 0.1 * height**2,
        "joint_optimality_pen": -0.5 * joint_err_mse,
        "joint_velocity_pen": -0.01 * joint_vel_mse,
        "torque_smoothness_pen": -0.05 * smooth_mse,
        "fallen_pen": -50*info["fallen"],
    }
    
    
    # TODO: THIS IS WHERE YOU EDIT THE COMPONENTS OF THE REWARD FUNCTION 
    # reward_components = {
    #     "upright_pen": 3.3 * upright**2,
    #     "height_pen": (3.2 * height) if upright >= 0.7 else (1.4 * height),
    #     "joint_optimality_pen": (-4.5 * joint_err_mse) if standing else 0.0,
    #     # "joint_velocity_pen": (-0.15 * joint_vel_mse) if standing else 0.0,
    #     "torque_smoothness_pen": 0.02 * smooth_mse
    # }
    
    # if writer is not None:                        
    #     for i in ["fallen", "falls"]:
    #         if info[i] is not None:
    #             writer.add_scalar(f"!Observations/{i}", lib.mean(float(info[i]), 0), writer_step)
            
    #     writer.add_scalars("!Rewards/all_contributions", reward_components, writer_step)
        
    #     writer.add_scalar("!Observations/upright_z", lib.mean(upright, 0), writer_step)
    #     writer.add_scalar("!Observations/height_m", lib.mean(height, 0), writer_step)
    #     writer.add_scalar("!Observations/on_ground", lib.mean(on_ground, 0), writer_step)
    #     writer.add_scalar("!Observations/sitting", lib.mean(sitting, 0), writer_step)
    #     writer.add_scalar("!Observations/standing", lib.mean(standing, 0), writer_step)
        
    #     writer.add_scalars("!Rewards/upright", {
    #         "penalty": lib.mean(reward_components["upright_pen"], -1),
    #         "measurement": lib.mean(upright, 0)
    #     }, writer_step)
        
    #     writer.add_scalars("!Rewards/height", {
    #         "penalty": lib.mean(reward_components["height_pen"], -1),
    #         "measurement": lib.mean(height, 0)
    #     }, writer_step)
    
    if is_gpu:
        return lib.sum(lib.stack(list(reward_components.values())), 0)
    else:
        return float(sum(reward_components.values()))

def high_level_reward(obs, info, writer=None, writer_step=0):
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
    """
    
     # TODO: THIS IS WHERE YOU EDIT THE COMPONENTS OF THE REWARD FUNCTION 
    reward_components = {
        "progress_pen": -0.0*(obs[HighLevelObs.PROGRESS_REM.value])**2,
        # "speed_pen": -0.0*(obs[HighLevelObs.FWD_SPEED.value] - 0.5)**2,
        "speed_pen": -5.0 if (obs[HighLevelObs.FWD_SPEED.value] < 0.0) else 0.0,
        "lat_pen": (-0.5*(obs[HighLevelObs.LAT_ERR.value]/0.52)**2) if (abs(obs[HighLevelObs.LAT_ERR.value]) > 0.52) else 0.0,
        "yaw_pen": -0.5*(2*obs[HighLevelObs.YAW_ERR.value])**2,
        "fallen_pen": (-150.0 if info["fallen"] else 0.5)
    }
    
    # if writer is not None:            
    #     BLACKLIST = [HighLevelObs.CLEAN_DIST, HighLevelObs.CLEAN_FWD, HighLevelObs.CLEAN_LEFT, HighLevelObs.RIVAL_DIST, HighLevelObs.RIVAL_FWD, HighLevelObs.RIVAL_LEFT]
    #     for o in HighLevelObs:
    #         if o not in BLACKLIST:
    #             writer.add_scalar(f"!Observations/{o.name}", obs[o.value], writer_step)
                    
    #     for i in ["time_s", "progress_m", "penalty_s", "lane_violation_s", "takedowns", "falls", "fallen", "adjusted_time_s", "rank"]:
    #         if info[i] is not None:
    #             writer.add_scalar(f"!Observations/{i}", np.array(info[i]), writer_step)
            
    #     writer.add_scalars("!Rewards/all_contributions", reward_components, writer_step)
        
    #     writer.add_scalars("!Rewards/lateral", {
    #         "penalty": reward_components["lat_pen"],
    #         "measurement": obs[HighLevelObs.LAT_ERR.value]
    #     }, writer_step)
        
    #     writer.add_scalars("!Rewards/yaw", {
    #         "penalty": reward_components["yaw_pen"],
    #         "measurement": obs[HighLevelObs.YAW_ERR.value]
    #     }, writer_step)
        
    #     writer.add_scalars("!Rewards/progress", {
    #         "penalty": reward_components["progress_pen"],
    #         "measurement": obs[HighLevelObs.PROGRESS_REM.value]
    #     }, writer_step)
        
    return sum(reward_components.values())