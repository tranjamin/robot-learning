import json
import os
import subprocess
import sys

# python code/custom_high.py [config.json]   (default code/custom_high.json; stage 2: code/custom_high_bad.json)
args = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "code/custom_high.json"))

capture_video = args.get("capture_video", None)
args.pop("capture_video", 0)

cmdargs = [["--" + str(k).replace("_", "-"), str(v)] for k,v in args.items()]
cmdargs = [x for l in cmdargs for x in l]

if capture_video is True:
    cmdargs.append("--capture-video")
elif capture_video is False:
    cmdargs.append("--no-capture-video")
subprocess.run(["python", "/workspace/1_Tournament/cleanrl_ppo.py"] + cmdargs)