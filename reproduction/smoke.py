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
    from predict_angle_student_v5 import DeployedStudent
    from train_strong_prior_v14 import ResidualShapeNet
    from strong_prior_network_v14 import DeployedResidualShapeNet
    from train_two_dataset_v3 import centre

    torch.set_num_threads(2)
    torch.manual_seed(42)
    x = torch.rand(2, 7, 128, 128)
    x[:, 4] = 0
    x[:, 4, 16:112, 20:108] = 1
    x[:, 5:] = 0
    target = centre(torch.randn(2, 128, 128), x[:, 4])
    families = (
        ("direct shape refiner", StudentNet(), DeployedStudent, False),
        ("legacy residual refiner", ResidualShapeNet(), DeployedResidualShapeNet, True),
    )
    for kind, model, deployed_type, residual in families:
        model.eval()
        shape = model.shape_forward(x)
        assert shape.shape == target.shape
        mean = (shape * x[:, 4]).sum((1, 2)) / x[:, 4].sum((1, 2))
        assert mean.abs().max() < 1e-4
        initial_shape = centre(x[:, 3] * 80, x[:, 4]) if residual else torch.zeros_like(shape)
        torch.testing.assert_close(shape, initial_shape, atol=1e-4, rtol=1e-5)
        loss = ((shape - target).abs() * x[:, 4]).sum() / x[:, 4].sum()
        loss.backward()
        gradient = model.output.weight.grad
        assert torch.isfinite(loss) and torch.isfinite(gradient).all()
        assert gradient.abs().sum() > 0
        print(kind, "forward/backward passed", tuple(shape.shape), float(loss.detach()))

        # A nonzero output checks actual export parity beyond zero initialization.
        with torch.no_grad():
            model.output.weight.add_(0.01 * torch.randn_like(model.output.weight))
            state = dict(model.state_dict())
            state["e0.0.weight"] = state["e0.0.weight"][:, :5].contiguous()
            deployed = deployed_type().eval()
            deployed.load_state_dict(state)
            torch.testing.assert_close(model.shape_forward(x), deployed(x[:, :5]))
        print(kind, "five-channel deployment passed")


if __name__ == "__main__":
    main()
