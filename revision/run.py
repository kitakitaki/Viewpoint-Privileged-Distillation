"""Run the audited revision after the original training pipeline."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()))


def main():
    import torch
    from revision import audit, prepare, train, evaluate, summarize, tables, qualitative, review
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    audit.main()
    prepare.fetch()
    prepare.virtual()
    prepare.kitti()
    evaluate.priors()
    train.prepare_raw()
    for prior in ("weak", "da"):
        for variant in ("raw", "no_angle"):
            for seed in train.SEEDS:
                {"weak": train.weak, "da": train.strong}[prior](variant, seed)
        evaluate.score(prior, "kitti", "pred", list(evaluate.ALL))
        for source in ("gt", "pred"):
            evaluate.score(prior, "scene20", source, list(evaluate.MAIN))
    summarize.main()
    review.evidence()
    review.summarize()
    tables.main()
    qualitative.main()


if __name__ == "__main__":
    main()
