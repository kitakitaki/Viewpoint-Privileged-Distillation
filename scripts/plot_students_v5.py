"""Show a fixed test-frame's vehicle geometry after all model selection."""

import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from angle_distill_v5 import GeometryData, RUN


def main():
    selection = json.loads((RUN / "frozen_selection.json").read_text())
    data = GeometryData("test")
    frame = min(int(row["frame"]) for row in data.rows)
    indices = [i for i, row in enumerate(data.rows) if int(row["frame"]) == frame]
    sources = {
        label: np.load(RUN / pattern.format(seed=42) / "shape_test.npy", mmap_mode="r")
        for label, pattern in selection["models"].items()
    }
    fig, axes = plt.subplots(
        len(indices), 5, figsize=(12, 2.3 * len(indices)), squeeze=False
    )
    metadata = []
    for row, index in enumerate(indices):
        x, target, valid, _ = data[index]
        target, mask = target.numpy(), valid.numpy() > 0
        arrays = [x[:3].numpy().transpose(1, 2, 0), target]
        titles = [f"Vehicle {row+1}: RGB", "Reference shape"]
        errors = {}
        for label, source in sources.items():
            shape = np.array(source[index])
            shape -= shape[mask].mean()
            error = float(abs(shape[mask] - target[mask]).mean())
            errors[label] = error
            arrays.append(shape)
            titles.append(f"{label}: {error:.3f} m")
        for col, (array, title) in enumerate(zip(arrays, titles)):
            axes[row, col].imshow(
                array if col == 0 else np.ma.masked_where(~mask, array),
                **({} if col == 0 else dict(cmap="coolwarm", vmin=-3, vmax=3)),
            )
            axes[row, col].set_title(title, fontsize=10)
            axes[row, col].axis("off")
        metadata.append(dict(index=index, frame=frame, errors_m=errors))
    fig.suptitle(
        "First evaluation frame, all manifest vehicles; shape scale -3 to +3 m"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(RUN / "student_shapes.png", dpi=190)
    (RUN / "student_shapes.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
