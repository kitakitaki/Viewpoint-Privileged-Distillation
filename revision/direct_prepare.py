"""Prepare fixed evaluation cohorts and the reused weak-prior auxiliary controls."""

import torch
from revision import audit, prepare, train, evaluate
from revision.common import SEEDS


def main():
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    audit.main()
    prepare.fetch()
    prepare.virtual()
    prepare.kitti()
    evaluate.priors()
    train.prepare_raw()
    for variant in ("raw", "no_angle"):
        for seed in SEEDS:
            train.weak(variant, seed)
    evaluate.score("weak", "kitti", "pred", list(evaluate.ALL))
    for source in ("pred", "gt"):
        evaluate.score("weak", "scene20", source, list(evaluate.MAIN))


if __name__ == "__main__":
    main()
