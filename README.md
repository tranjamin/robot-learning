## Commands

Linux: run commands normally in shell
Windows: run commands in **WSL** (first, you must permit docker to use WSL)

```sh
make build # builds the docker image
make train_low # trains our low-level policy (custom_low.py)
make train_high # trains our high-level policy (custom_high.py)
make watch_low # creates a video of our low-level policy, after training
make watch_high # creates a video of our high-level policy, after training
make tensorboard # open the tensorboard (for reward and training graphs) - then navigate to localhost:6006 on web
make tensorboard_low # open the tensorboard for just the most recent low level training
make tensorboard_high # open the tensorboard for just the most recent high level training
```

## Editing

The main thing to edit currently are the reward functions for the high-level and low-level policy. These are annotated with `#TODO` in `t1_envs.py`. The idea behind this is to split the rewards into different components (for example, one component which rewards moving quickly and one which rewards staying in the lane) - then, we can graph them individually and make more informed decisions on how to correctly weight each component.

Thus, to modify the rewards all you need to do is change the dictionaries called `reward_components`. **These are marked by `#TODO` in `t1_envs.py`.** You can change the weights of each component, change the functions to a different shape, or even add extra components to the dictionaries. **You do not need to update anything else**.

If you wish to change the parameters of the environment or the algorithm, you can modify these in `code/custom_high.json` or `custom_low.json`. But at the moment, the reward functions should be the main focus.

To test your reward function, run `make train_low` or `make train_high`. Note that, if `"capture_video": true` is set in the `.json` file, this will take significantly longer but will periodically create videos of the training (saved to `videos/`). Good for running overnight. 

To examine the results, run `make tensorboard` in a new terminal (`wsl` for Windows). Then, you can open `localhost:6006` in your web browser and see the results of every training you have run. Because each training creates multiple "runs" in tensorboard and this can be confusing, you can run `make clean` before training to remove old runs, or manually delete them in the `runs/` folder. On tensorboard, you can see the following:
- `!Observations` - these show relevant parts of the observation (i.e., speed of the duck), including some processed information.
- `!Rewards` - these show 1) all of the different reward components graphed together, so you can check to make sure their magnitude is correct, and 2) selected rewards plotted with their raw observations, so you can make sure your reward functions are working as intended.
- `Charts` and `Losses` - these show training data about the PPO algorithm, not so useful.

Note that the observations and rewards are over the entire training process and many episodes. But you should be able to see where each individual episode starts and ends.


**The graphs do not save the weights or the reward function in any way - thus, if you find good weightings, write them down somewhere!**

## GPU

The files for the GPU are separate to that of the regular files and are somewhat different. We must copy over the edits from the CPU files are follows:

- in `t1_envs.py`, we set the (default) parameters of the tasks in `make_low_level_task_design` and `make_high_level_task_design`. We must copy over these changes to `custom_gpu.py` in `low_task()` and (a new) `high_task()`.
- in `t1_envs.py`, we designed the reward functions in `CustomHighLevelReward` and `CustomLowLevelReward`, as well as changing the conditions for termination. We must copy over these changes to the reward function in `low_task` and (a new) `high_task`. I'm not yet sure how to change the termination condition.
- we also changed some stuff in `cleanrl_ppo.py`. we should diff these changes and copy them over to `gpu_ppo.py`. 

# Setup

1. You need Docker, CMake and Git installed
2. Build the docker image: `make build`
3. Then do whatever you want

# Summary:

We need to implement two robot policies: a low-level one and a high-level one. The low-level one is responsible for ensuring the robot can walk where directed and stand up if it has been pushed over. The high-level one is responsible for then telling the robot where to walk. `Tournament1_Handout.pdf` tells us the inputs (observations) to these policies and the outputs (actions).

In order to train new policies, we must design simulated tasks for the robot to solve. They provide two environments, `WalkEnv` and `ViennaTournamentEnv`, which our duck can be loaded into. We then need to turn these environments into tasks, which comprise of three things which we need to design:
- a neural network which maps (s, a, r, s') -> action
- a reward function ("reward wrapper") to compute the reward from the environment
- a post-processing wrapper ("action wrapper") which translates the neural network outputs into actual actions - usually just a scaling factor

For each task, we choose an environment and implement the reward and action wrappers, and then register this environment with `Gymnasium`. All of this is done in `t1_envs.py` and there is already an example of how to do this for both the low-level policy and high-level policy, also in `t1_envs.py`. We can freely edit this file.

We can just use the baseline PPO, which is in `cleanrl_ppo.py` (or `gpu_ppo.py` if using a GPU). We can freely edit this file, or also include other algorithms (good implementations are here: `github.com/vwxyzjn/cleanrl`).

Once we have designed the task and the neural network, we can train the network. For the examples, we can train this with `python cleanrl_ppo.py --env-id T1/LowStand-v0 --num-envs 8 --num-steps 256 --total-timesteps 500000 --onnx-out low_stand.onnx`. For our code, we can write a python script, which we put in `code/` and train with `make train SCRIPT=/code/our_script.py ARGS='...'`. These will output an `onnx` file which represents our trained network.

Now we have trained our high-level and low-level policies, we can do a few things.
- We can watch a video of what our policy does. An example of how to do this is `make watch_low`.
- We can show the learning curves of our training. `make tensorboard` will show the learning curves of all trainings we have ever done.
- We can evaluate our policies, on the training field (`make evaluate`) or with an example tournamnet (`make scrimmage`)

# Important Files

- `Tournament1_Handout.pdf`: overview of the problem, constraints, and tips
- `Makefile`: all the different make commands. Running `make help` will explain what each command does
- `code/`: the folder where all of our training code goes
- `cleanrl_ppo.py`: an implementation of PPO which we can use or modify as we wish
- `t1_envs.py`: where we define the reward function and tasks used to train our robot

We should not modify anything else (except for `watch.py` and the gpu files, but this is not so important).  


