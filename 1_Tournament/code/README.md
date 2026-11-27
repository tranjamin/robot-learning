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
