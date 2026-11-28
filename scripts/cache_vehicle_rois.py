"""Decode each vehicle ROI once for matched B/C/D training."""

from __future__ import annotations

import sys

import numpy as np

from train_shape_refiner import ROI_CACHE, SIZE, VehicleShapeDataset


def main() -> None:
    ROI_CACHE.mkdir(parents=True, exist_ok=True)
    for split in sys.argv[1:] or ("train", "val", "test"):
        dataset = VehicleShapeDataset(split, "B", use_cache=False)
        names = ("inputs", "target", "valid")
        temporary = {name: ROI_CACHE / f"{split}_{name}.tmp.npy" for name in names}
        inputs = np.lib.format.open_memmap(temporary["inputs"], mode="w+", dtype=np.float32, shape=(len(dataset), 5, SIZE, SIZE))
        target = np.lib.format.open_memmap(temporary["target"], mode="w+", dtype=np.float32, shape=(len(dataset), SIZE, SIZE))
        valid = np.lib.format.open_memmap(temporary["valid"], mode="w+", dtype=bool, shape=(len(dataset), SIZE, SIZE))
        for index in range(len(dataset)):
            image, shape_target, mask, _ = dataset[index]
            inputs[index] = image[:5].numpy()
            target[index] = shape_target.numpy()
            valid[index] = mask.numpy()
            if (index + 1) % 500 == 0:
                print(f"{split}: {index + 1}/{len(dataset)} ROIs", flush=True)
        del inputs, target, valid
        for name in names:
            temporary[name].replace(ROI_CACHE / f"{split}_{name}.npy")
        print(f"{split}: cached {len(dataset)} ROIs", flush=True)


if __name__ == "__main__":
    main()
