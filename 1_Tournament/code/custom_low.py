import json
import os
import subprocess

args: dict = json.load(open("code/custom_low.json"))

capture_video = args.get("capture_video", None)
algorithm = args.get("algorithm", "PPO")
args.pop("algorithm", 0)
args.pop("capture_video", 0)

cmdargs = [["--" + str(k).replace("_", "-"), str(v)] for k,v in args.items()]
cmdargs = [x for l in cmdargs for x in l]

if capture_video is True:
    cmdargs.append("--capture-video")
elif capture_video is False:
    cmdargs.append("--no-capture-video")

if algorithm == "PPO":
    subprocess.run(["python", "/workspace/1_Tournament/cleanrl_ppo.py"] + cmdargs)
elif algorithm == "SAC":
    subprocess.run(["python", "/workspace/1_Tournament/cleanrl_sac.py"] + cmdargs)
else:
    raise RuntimeError("Unsupported algorithm. Please choose 'SAC' or 'PPO'")