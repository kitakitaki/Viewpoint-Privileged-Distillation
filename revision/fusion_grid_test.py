"""Evaluate validation-selected fusion weights at the fixed native KITTI pixels."""

import argparse
from pathlib import Path
import shutil

import numpy as np
import torch
from torch import nn

from revision.common import SEEDS, RUN, read, write, sha256
from revision.direct import paths, load_shape
from revision import evaluate
from revision.summarize import METRICS, paired


class Fusion(nn.Module):
    def __init__(self, main, real, weight):
        super().__init__()
        self.main, self.real, self.weight = main, real, weight

    def forward(self, x):
        return (1-self.weight)*self.main(x) + self.weight*self.real(x)

    def shape_forward(self, x):
        return self.forward(x)


def score(root, study):
    selection = read(root / "selection.json")
    sources = ("revision/fusion_grid_test.py", "revision/evaluate.py")
    snapshot = root / "test_source"
    snapshot.mkdir(exist_ok=True)
    for file in sources:
        shutil.copyfile(file, snapshot / Path(file).name)
    fingerprints = {str(path):sha256(path) for prior in ("weak", "da")
        for seed in SEEDS for method,path in paths(study, prior, seed).items()
        if method in ("angle", "real")}
    write(root / "test_protocol.json", dict(selection_sha256=sha256(root / "selection.json"),
        selection_split="Scene18", test_split="fixed KITTI cohort",
        test_used_for_selection=False, checkpoints=fingerprints,
        cohort_sha256=sha256(RUN / "kitti/vehicles.json"),
        source_hashes={p:sha256(p) for p in sources}, evaluation_cudnn_tf32=False))
    cache, configurations = {}, {}

    def checkpoint_provider(prior, seed):
        selected = paths(study, prior, seed)
        configurations[selected["angle"]] = (
            selected["real"], selection["results"][prior]["selected"]["weight_real"])
        return dict(selected=selected["angle"], real_only=selected["real"])

    def model_loader(path, prior):
        def load(file):
            if file not in cache:
                cache[file] = load_shape(file, prior)
            return cache[file]
        if path in configurations:
            other, weight = configurations[path]
            return Fusion(load(path), load(other), weight).eval()
        return load(path)

    for prior in ("weak", "da"):
        evaluate.score(prior, "kitti", "pred", ["selected", "real_only"],
            output_root=root, checkpoint_provider=checkpoint_provider, model_loader=model_loader)
        cache.clear()
        torch.cuda.empty_cache()


def summarize(root, study):
    mapping = {r["frame"]:r["drive"] for r in read(RUN / "kitti_mapping_audit.json")["new_rows"]}
    result, comparisons, sources = {}, {}, {}
    for prior in ("weak", "da"):
        result[prior] = {}
        records = {}
        for method in ("previous_weight", "selected", "real_only"):
            base = study if method == "previous_weight" else root
            name = "real" if method == "previous_weight" else method
            files = [base / f"evaluation/{prior}/kitti_pred/{name}_seed{seed}.json" for seed in SEEDS]
            records[method] = [read(p) for p in files]
            sources.update({str(p):sha256(p) for p in files})
            result[prior][method] = {}
            for metric in METRICS:
                values = [float(np.mean([r[metric] for r in rows])) for rows in records[method]]
                result[prior][method][metric] = dict(mean=float(np.mean(values)),
                    sample_sd=float(np.std(values, ddof=1)), per_seed=values)
        identity = lambda rows:[(r["frame"], r["object_id"], r["reference_pixels"]) for r in rows]
        reference = identity(records["previous_weight"][0])
        assert all(identity(rows)==reference for values in records.values() for rows in values)
        groups = [mapping[row["frame"]] for row in records["selected"][0]]
        comparisons[prior] = paired(records["previous_weight"], records["selected"], groups)
    write(root / "test_results.json", dict(results=result, previous_to_selected=comparisons,
        sources=sources, observations=540, images=228, reference_pixels=253947,
        selection_sha256=sha256(root / "selection.json")))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, default=Path("runs/direct_v18"))
    parser.add_argument("--run-root", type=Path,
        default=Path("workspaces/fusion_grid_v19/runs/fusion_grid_v19"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    score(args.run_root, args.study_root)
    summarize(args.run_root, args.study_root)
    print("FROZEN_WEIGHT_TEST_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
