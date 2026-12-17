# Group G?? - Tournament 1 training code

Put your training scripts (or notebooks) and your report `report.pdf` (at most 2 pages:
algorithms, rewards, training plots, final numbers; see the handout) here. Everything in
this folder is uploaded with `make package` (rule R1: the course staff review it). Start from the two examples
in `1_Tournament/` (`t1_envs.py` for tasks and wrappers, `cleanrl_ppo.py` or any CleanRL script) if you like.

## Low level (-> `low.onnx`)
- Script(s):
- Algorithm and settings:
- Reward (and why):
- Starts / terrain / commands:
- Training budget (steps, cores, wall time):
- Result (get-up rate, speed, falls), learning curve:

## High level (-> `high.onnx`)
- Script(s):
- Algorithm and settings:
- Reward (and why):
- Lanes / opponents:
- Training budget:
- Result (practice races: `make evaluate POLICY=submission`), learning curve:

## How to reproduce
```
make train SCRIPT=code/<your low-level script>.py ARGS="..."
make train SCRIPT=code/<your high-level script>.py ARGS="..."
make export HIGH=high.onnx LOW=low.onnx GROUP=G?? TEAM="..." MEMBERS='"..." "..."'
```


## Saved Configurations

### High Level Policy 1

This performed quite well and was able to complete the race without falling. It had difficulty turning corners (it overshot them into the next lane and took quite some time to get back in their own lane) and was quite slow, finishing around the same time as all other ducks. Positive episode return started at around iteration 270/470

Saved to `checkpoints/high_level_one.cleanrl_model`.

```py
reward_components = {
    "progress_pen": -0.0*(obs[HighLevelObs.PROGRESS_REM.value])**2,
    # "speed_pen": -0.0*(obs[HighLevelObs.FWD_SPEED.value] - 0.0)**2,
    "speed_pen": -5.0 if (obs[HighLevelObs.FWD_SPEED.value] < 0.0) else 0.0,
    "lat_pen": (-0.5*(obs[HighLevelObs.LAT_ERR.value]/0.52)**2) if (abs(obs[HighLevelObs.LAT_ERR.value]) > 0.52) else 0.0,
    "yaw_pen": -0.3*(2*obs[HighLevelObs.YAW_ERR.value])**2,
    "fallen_pen": (-150.0 if info["fallen"] else 0.5)
}
```

```json
{
    "env_id": "T1/CustomHighLevel-v0",
    "num_envs": 8,
    "total_timesteps": 480000,
    "onnx_out": "high.onnx",
    "learning_rate": 3e-4,
    "num_steps": 128,
    "gamma": 0.99,    
    "capture_video": false
}
```

### High Level Development 1:

```py
# TODO: THIS IS WHERE YOU EDIT THE COMPONENTS OF THE REWARD FUNCTION 
reward_components = {
    "speed_pen": -3*lib.square(obs[:, HighLevelObs.FWD_SPEED.value] - 0.8),
    "lat_pen": -5*lib.square(obs[:, HighLevelObs.LAT_ERR.value]/0.52),
}

if d_possible:
    pass
```

```json
{
    "algorithm": "PPO",
    "env_id": "T1/CustomHighLevel-v0",
    "num_envs": 2048,
    "total_timesteps": 30000000,
    "onnx_out": "high.onnx",
    "learning_rate": 3e-4,
    "num_steps": 48,
    "gamma": 0.99,    
    "capture_video": false
}
```

```py
class HighLevelDefaults():
    """
    The default environment parameters for the high-level task
    """
    
    LOW_LEVEL = "best_policies/best_low.onnx"
    LANE = "random"
    OPPONENTS = ("clean", "clean", "clean")
    EPISODE_TIMEOUT = ?
    SCALE = (1.0, 0.2, 0.2)
```