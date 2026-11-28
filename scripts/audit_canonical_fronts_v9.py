"""Show newly eligible car-axis signs before releasing coordinate labels."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

RUN = Path("runs/canonical_shape_v9")


def main():
    geometry = json.loads((RUN / "canonical_geometry.json").read_text(encoding="utf-8"))
    rows = json.loads(
        (Path(geometry["real_cache"]) / "rows.json").read_text(encoding="utf-8")
    )
    previous = json.loads(
        Path("runs/realcar_shape_v8/geometric_angles.json").read_text(encoding="utf-8")
    )["verified_front_signs"]
    new = [
        (car, obj)
        for car, obj in geometry["objects"].items()
        if obj["eligible"] and car not in previous
    ]
    evidence = []
    if new:
        fig, axes = plt.subplots(len(new), 2, figsize=(9, 3 * len(new)), squeeze=False)
        for i, (car, obj) in enumerate(new):
            current = [r for r in rows if r["car"] == car]
            basis = np.asarray(obj["basis_left_up_forward"])
            center = np.asarray(obj["world_reference_origin"]) + basis @ np.asarray(
                obj["center_local"]
            )
            bearing = np.array(
                [
                    (np.asarray(r["camera_position"]) - center) @ basis[:, 2]
                    for r in current
                ]
            )
            plus, minus = current[int(bearing.argmax())], current[int(bearing.argmin())]
            for col, (name, row) in enumerate(
                (("+ axis view", plus), ("- axis view", minus))
            ):
                with Image.open(row["rgb_path"]) as image:
                    image = image.convert("RGB").crop(tuple(row["box"]))
                    image.thumbnail((450, 350))
                    axes[i, col].imshow(image)
                axes[i, col].set_title(f"{car[:19]} {name}", fontsize=9)
                axes[i, col].axis("off")
            evidence.append(
                dict(
                    car=car,
                    plus_frame=plus["frame"],
                    minus_frame=minus["frame"],
                    verified=False,
                )
            )
        fig.tight_layout()
        fig.savefig(RUN / "new_axis_signs.png", dpi=140)
    (RUN / "new_axis_signs.json").write_text(
        json.dumps(evidence, indent=2), encoding="utf-8"
    )
    counts = {s: len({rows[i]["car"] for i in []}) for s in []}
    for split in ("train", "val", "test"):
        split_rows = [r for r in rows if r["split"] == split]
        ids = geometry["selected_indices"][split]
        counts[split] = dict(
            images=len(ids), cars=len({split_rows[i]["car"] for i in ids})
        )
    print(json.dumps(dict(new_axis_signs=evidence, selected=counts)), flush=True)


if __name__ == "__main__":
    main()
