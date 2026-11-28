"""Recover the original frozen detector masks for native-resolution centering."""

from collections import defaultdict

import numpy as np
from PIL import Image
import torch
from torchvision.models.detection import (
    maskrcnn_resnet50_fpn,
    MaskRCNN_ResNet50_FPN_Weights,
)

from cache_v3_priors import square
from depth_anything_v14 import DATA, ROOT, read, write


@torch.no_grad()
def main():
    directory = DATA / "kitti/masks"
    directory.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for row in read("runs/kitti_confirmation_v13/vehicles.json"):
        groups[row["frame"]].append(row)
    detector = (
        maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT)
        .cuda()
        .eval()
    )
    verified = 0
    for fi, (frame, rows) in enumerate(groups.items(), 1):
        path = directory / f"{frame}.npz"
        if not path.exists():
            rgb = np.asarray(
                Image.open(
                    f"data/kitti_confirmation_v13/training/image_2/{frame}.png"
                ).convert("RGB")
            )
            x = torch.from_numpy(rgb.transpose(2, 0, 1).astype("float32") / 255).cuda()
            result = detector([x])[0]
            masks = {}
            for row in rows:
                found = []
                for i, (label, score) in enumerate(
                    zip(result["labels"].tolist(), result["scores"].tolist())
                ):
                    if (
                        label == 3
                        and abs(score - row["detector_score"]) < 1e-5
                        and tuple(square(result["boxes"][i].cpu().tolist()))
                        == tuple(row["box"])
                    ):
                        found.append(i)
                assert len(found) == 1, (frame, row["object_id"], found)
                mask = result["masks"][found[0], 0].cpu().numpy() >= 0.5
                assert int(mask.sum()) == row["mask_pixels"]
                masks[str(row["object_id"])] = mask
            np.savez_compressed(path, **masks)
        with np.load(path) as saved:
            for row in rows:
                assert int(saved[str(row["object_id"])].sum()) == row["mask_pixels"]
                verified += 1
        if fi % 40 == 0:
            print("MASK_VERIFY", fi, len(groups), verified, flush=True)
    write(
        ROOT / "native_mask_verification.json",
        dict(
            cars=verified,
            images=len(groups),
            original_mask_pixels_match=True,
            original_boxes_and_scores_match=True,
            detector_unchanged=True,
        ),
    )


if __name__ == "__main__":
    main()
