"""Check model input/output and gradient contracts without data or checkpoints."""

import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    if not (workspace / "reproduction-workspace.json").exists():
        raise SystemExit("Initialize an independent workspace first.")
    os.chdir(workspace)
    sys.path.insert(0, str(workspace / "scripts"))
    import torch
    from angle_distill_v5 import StudentNet
    from train_strong_prior_v14 import ResidualShapeNet
    from train_two_dataset_v3 import centre

    torch.set_num_threads(2)
    torch.manual_seed(42)
    x = torch.rand(2, 7, 128, 128)
    x[:, 4] = 0
    x[:, 4, 16:112, 20:108] = 1
    x[:, 5:] = 0
    target = centre(torch.randn(2, 128, 128), x[:, 4])
    for kind, model in (("weak", StudentNet()), ("strong", ResidualShapeNet())):
        model.eval()
        shape = model.shape_forward(x)
        assert shape.shape == target.shape
        mean = (shape * x[:, 4]).sum((1, 2)) / x[:, 4].sum((1, 2))
        assert mean.abs().max() < 1e-4
        if kind == "strong":
            assert torch.allclose(shape, centre(x[:, 3] * 80, x[:, 4]), atol=1e-4)
        loss = ((shape - target).abs() * x[:, 4]).sum() / x[:, 4].sum()
        loss.backward()
        gradient = model.output.weight.grad
        assert torch.isfinite(loss) and torch.isfinite(gradient).all()
        assert gradient.abs().sum() > 0
        print(kind, "forward/backward passed", tuple(shape.shape), float(loss.detach()))


if __name__ == "__main__":
    main()
