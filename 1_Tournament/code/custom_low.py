import json
import os
import subprocess

args: dict = json.load(open("code/custom_low.json"))

capture_video = args.get("capture_video", None)
args.pop("capture_video", 0)

cmdargs = [["--" + str(k).replace("_", "-"), str(v)] for k,v in args.items()]
cmdargs = [x for l in cmdargs for x in l]

if capture_video is True:
    cmdargs.append("--capture-video")
elif capture_video is False:
    cmdargs.append("--no-capture-video")

subprocess.run(["python", "/workspace/1_Tournament/cleanrl_ppo.py"] + cmdargs)