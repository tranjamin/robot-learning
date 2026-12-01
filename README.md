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

## Commands

Linux: run commands normally in shell
Windows: run commands in **WSL** (first, you must permit docker to use WSL)

```sh
make build # builds the docker image
make train_low # trains our low-level policy (custom_low.py)
make train_high # trains our high-level policy (custom_high.py)
make watch_low # creates a video of our low-level policy, after training
make watch_high # creates a video of our high-level policy, after training
```