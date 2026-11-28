"""Select replay formulations on Scene18 before any road test evaluation."""

import shutil
from pathlib import Path

import torch

from angle_distill_v5 import write_json
from realcar_transfer_v7 import RUN
from train_relative_head_v7 import train as head_train
from transfer_geometry_features_v7 import train as feature_train


def main():
    torch.set_num_threads(4)
    snapshot = RUN / "replay_source"
    snapshot.mkdir(exist_ok=True)
    for name in (
        "train_relative_head_v7.py",
        "transfer_geometry_features_v7.py",
        "pilot_replay_v7.py",
        "realcar_transfer_v7.py",
    ):
        shutil.copyfile(Path("scripts") / name, snapshot / name)
    head = []
    for source in ("none", "real", "vkitti"):
        head.append(head_train(42, source))
        write_json(RUN / "relative_head_pilot_seed42.json", head)
    score = lambda r: r["best_validation_shape_mae_m"]
    if score(head[1]) < min(score(head[0]), score(head[2])):
        write_json(
            RUN / "replay_pilot_selection.json",
            dict(
                selected="relative_head",
                trials=head,
                decision="Validation-only positive pilot; repeat seeds before testing",
            ),
        )
        return
    features = []
    for source in ("real", "vkitti"):
        features.append(feature_train(42, source))
        write_json(RUN / "feature_replay_pilot_seed42.json", features)
    positive = score(features[0]) < min(score(head[0]), score(features[1]))
    write_json(
        RUN / "replay_pilot_selection.json",
        dict(
            selected="feature_replay" if positive else None,
            head_trials=head,
            feature_trials=features,
            decision="Scene18 only; road test scores not computed",
        ),
    )


if __name__ == "__main__":
    main()
