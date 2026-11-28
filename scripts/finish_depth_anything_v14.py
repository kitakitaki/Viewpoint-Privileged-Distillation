"""Run frozen evaluation/export and the RGB demo after every training arm ends."""

from pathlib import Path
import subprocess
import sys
import time

ROOT=Path("runs/depth_anything_v14")
KINDS=("teacherB","teacherD","direct","studentB","studentD","aux_none","aux_vkitti","aux_real")


def main():
    expected=[ROOT/"strong_prior"/f"{kind}_seed{seed}"/"complete.json" for seed in (42,7,123) for kind in KINDS]
    previous=-1
    while True:
        count=sum(p.exists() for p in expected)
        if count!=previous:
            print("COMPLETED_ARMS",count,len(expected),flush=True)
            previous=count
        if count==len(expected):
            break
        time.sleep(30)
    time.sleep(5)
    for script in ("evaluate_strong_prior_v14.py","predict_strong_prior_v14.py"):
        print("RUNNING",script,flush=True)
        subprocess.run([sys.executable,"-u",str(Path("scripts")/script)],check=True)
    print("FROZEN_EVALUATION_AND_RGB_DEMO_COMPLETE",flush=True)


if __name__=="__main__":
    main()
