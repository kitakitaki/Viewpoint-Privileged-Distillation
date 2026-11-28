"""Check exact starting behavior and frozen-feature boundaries on CPU."""

import json
import torch

from pretrained_geometry_residual_v10 import GeometryResidual, RUN
from train_two_dataset_v3 import per_mean, centre


def main():
    torch.set_num_threads(2)
    torch.manual_seed(10)
    model = GeometryResidual(42).train()
    x = torch.rand(2, 7, 128, 128)
    x[:, 4] = (x[:, 4] > 0.3).float()
    statistics = model.encoder.bn1.running_mean.clone()
    prediction, coordinates, delta = model.forward_outputs(x)
    with torch.no_grad():
        base = model.base(x[:, :5])
    difference = float((prediction - base).abs().max())
    assert difference == 0
    desired = base + centre(0.1 * x[:, 0], x[:, 4])
    loss = (prediction - desired).abs().mean() + 0.1 * coordinates.square().mean()
    loss.backward()
    assert all(p.grad is None for p in model.base.parameters())
    assert all(p.grad is None for p in model.encoder.parameters())
    assert model.residual_output.weight.grad.abs().sum() > 0
    assert torch.equal(statistics, model.encoder.bn1.running_mean)
    with torch.no_grad():
        model.residual_output.weight.normal_(0, 0.1)
        _, _, delta = model.forward_outputs(x)
        mean_error = float(per_mean(delta, x[:, 4]).abs().max())
    assert mean_error < 1e-6
    RUN.mkdir(exist_ok=True)
    result = dict(
        zero_correction_matches_base_exactly=difference == 0,
        frozen_base_has_no_gradients=True,
        frozen_encoder_has_no_gradients=True,
        batch_norm_statistics_unchanged=True,
        correction_head_has_gradient=True,
        mask_centering_error_m=mean_error,
        device="cpu",
        pretrained_weights="existing cached ImageNet ResNet18",
        inference_angle_inputs=False,
    )
    (RUN / "implementation_checks.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
