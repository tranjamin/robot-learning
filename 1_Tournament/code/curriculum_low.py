"""Low level as a 3-stage curriculum with cleanrl_ppo.py and the tasks in t1_envs.py:

    1. T1/LowSit-v0       lying on the ground -> sitting crouch          -> low_sit.onnx
    2. T1/LowSitStand-v0  sitting (or lying) -> standing, stay up        -> low_stand.onnx
    3. T1/LowGated-v0     get-up net + base_walker: base_walker walks once the duck is up, the get-up net
                          learns to get up from anything and hand over to it               -> low.onnx
    4. T1/LowGatedCourse-v0  stage 3 on the race course (hills, washboard, corners), fine-tuning -> low_course.onnx
       (not run by default: make train SCRIPT=code/curriculum_low.py ARGS="--from course --to course --init ...")

Each stage starts from the previous stage's network (its best checkpoint) via --init-from.
Settings (steps per stage, PPO parameters) are in code/curriculum_low.json.

    make train SCRIPT=code/curriculum_low.py                     # all three stages
    make train SCRIPT=code/curriculum_low.py ARGS="--from stand --init runs/<sit run>/best.cleanrl_model"
"""
import argparse
import glob
import json
import os
import subprocess
import sys

STAGES = ["sit", "stand", "gated", "course"]


def newest_run(exp_name):
    runs = sorted(glob.glob(f"runs/*__{exp_name}__*"), key=os.path.getmtime)
    return runs[-1] if runs else None


def checkpoint_of(run_dir, exp_name):
    best = f"{run_dir}/best.cleanrl_model"
    return best if os.path.exists(best) else f"{run_dir}/{exp_name}.cleanrl_model"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="code/curriculum_low.json")
    p.add_argument("--from", dest="first", default="sit", choices=STAGES, help="first stage to train")
    p.add_argument("--to", dest="last", default="gated", choices=STAGES, help="last stage to train")
    p.add_argument("--init", default=None, help=".cleanrl_model to start the first stage from")
    a = p.parse_args()

    cfg = json.load(open(a.config))
    common = cfg["common"]
    init = a.init
    for stage in STAGES[STAGES.index(a.first): STAGES.index(a.last) + 1]:
        args = {**common, **cfg[stage]}
        exp_name = f"curr_{stage}"
        cmd = [sys.executable, "/workspace/1_Tournament/cleanrl_ppo.py", "--exp-name", exp_name, "--no-capture-video"]
        for k, v in args.items():
            cmd += ["--" + k.replace("_", "-"), str(v)]
        if init:
            cmd += ["--init-from", init]
        print(f"\n=========== stage {stage}: {args['env_id']} ({args['total_timesteps']} steps)"
              f"{' from ' + init if init else ' from scratch'} ===========", flush=True)
        if subprocess.run(cmd).returncode != 0:
            sys.exit(f"stage {stage} failed")
        run_dir = newest_run(exp_name)
        init = checkpoint_of(run_dir, exp_name)
        print(f"=========== stage {stage} done: {run_dir}, next stage starts from {init} ===========", flush=True)
