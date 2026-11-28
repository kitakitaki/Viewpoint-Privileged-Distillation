"""Validation-only pilots using the frozen expanded passenger-vehicle cache."""

import hashlib
import json
import shutil
from pathlib import Path

import torch

from realcar_transfer_v7 import RUN, adapt, pretrain
from angle_distill_v5 import write_json


def main():
    torch.set_num_threads(4)
    snapshot = RUN / "pilot_source"
    snapshot.mkdir(exist_ok=True)
    files = ["realcar_transfer_v7.py", "cache_realcar_v7.py", "pilot_realcar_v7.py"]
    hashes = {}
    for name in files:
        source = Path("scripts") / name
        shutil.copyfile(source, snapshot / name)
        hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    write_json(snapshot / "sha256.json", hashes)
    trials = []
    for auxiliary, pairwise in [
        ("vkitti", False),
        ("real", False),
        ("real", True),
        ("vkitti", True),
    ]:
        trials.append(adapt(42, auxiliary, 0.03, "expanded", pairwise))
        write_json(RUN / "expanded_pilot.json", trials)
    # A standalone relative-shape stage tests the originally proposed two-stage route.
    for normalization in ("frame", "car"):
        pretrain(42, "expanded", normalization, epochs=20)
    write_json(
        RUN / "pilot_validation_selection.json",
        {
            "trials": trials,
            "best": min(trials, key=lambda r: r["best_validation_shape_mae_m"]),
            "selection_data": "Scene18 validation only; road test scores not computed",
        },
    )


if __name__ == "__main__":
    main()
