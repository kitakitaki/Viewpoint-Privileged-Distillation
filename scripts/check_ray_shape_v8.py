"""Check camera mapping, scale cancellation and exported inference weights."""

import json

import numpy as np
import torch

from ray_shape_v8 import (
    RUN,
    RayNet,
    SplitInput,
    export_state,
    ray_axes,
    RealData,
    RoadData,
)
from train_two_dataset_v3 import centre


def main():
    torch.set_num_threads(2)
    torch.manual_seed(91)
    box = (100, 200, 612, 712)
    k = np.array([[700, 0, 620], [0, 700, 188], [0, 0, 1]])
    rx, ry = ray_axes(box, k)
    # Reflection in the calibrated full-image principal plane.
    reflected = (2 * k[0, 2] - box[2] + 1, box[1], 2 * k[0, 2] - box[0] + 1, box[3])
    rrx, rry = ray_axes(reflected, k)
    np.testing.assert_allclose(rrx, -rx[::-1], atol=1e-7)
    np.testing.assert_array_equal(rry, ry)
    real, road = RealData(), RoadData()
    x, z, v, _ = real[0]
    i = real.indices[0]
    raw = torch.from_numpy(np.array(real.z[i], dtype="float32"))
    length = real.lengths[real.rows[i]["car"]]["length"]
    torch.testing.assert_close(
        z, 4.5 * centre(raw * 3.7, v) / (length * 3.7), atol=2e-6, rtol=1e-5
    )
    model = RayNet().eval()
    initial = "runs/angle_distill_v5/student_warpD_f0.5_l0.1_seed42_initB_flip/best.pt"
    model.load_state_dict(
        torch.load(initial, map_location="cpu", weights_only=False)["model"]
    )
    model.e0[0] = SplitInput(model.e0[0])
    with torch.no_grad():
        model.e0[0].rays.weight.normal_(0, 0.001)
        split = model.shape_forward(x[None])
        fused = RayNet().eval()
        fused.load_state_dict(export_state(model))
        exported = fused.shape_forward(x[None])
    fusion_error = float((split - exported).abs().max())
    torch.testing.assert_close(split, exported, atol=1e-5, rtol=1e-5)
    selected = [real.rows[i] for i in real.indices]
    result = dict(
        reflection="passed: reverse ray grid and negate x",
        arbitrary_scanner_scale_cancellation="passed",
        split_convolution_export_max_error=fusion_error,
        real_training_images=len(real),
        real_training_vehicles=len(set(r["car"] for r in selected)),
        road_training_images=len(road),
        reference_length_is_numerical_unit=True,
        inference_requires_known_intrinsics=True,
        inference_requires_observation_angle=False,
    )
    (RUN / "implementation_checks.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
