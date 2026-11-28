"""Conservative-rate adaptation, with pure RGB/mask auxiliary supervision."""

import shutil
from pathlib import Path

import torch

from angle_distill_v5 import write_json
from realcar_transfer_v7 import RUN, adapt


def main():
    torch.set_num_threads(4)
    snapshot = RUN / "gentle_source"
    snapshot.mkdir(exist_ok=True)
    for name in ("realcar_transfer_v7.py", "gentle_realcar_v7.py"):
        p = Path("scripts") / name
        shutil.copyfile(p, snapshot / name)
    trials = []
    for mode in (None, "D"):
        for auxiliary in ("vkitti", "real"):
            trials.append(
                adapt(
                    42,
                    auxiliary=auxiliary,
                    strength=0.03,
                    source="expanded",
                    distillation=mode,
                    learning_rate=1e-4,
                    auxiliary_prior="zero",
                    cosine=True,
                )
            )
            write_json(RUN / "gentle_pilot.json", trials)


if __name__ == "__main__":
    main()
