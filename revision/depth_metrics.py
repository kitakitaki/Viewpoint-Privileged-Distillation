"""Positive-depth metrics, with instance shape measured on the same references."""

import numpy as np

STANDARD = ("abs_rel", "sq_rel", "rmse_m", "rmse_log", "delta1", "delta2", "delta3")
SHAPE = ("absolute_mae_m", "shape_mae_m", "mean_depth_mae_m")
MAIN = ("abs_rel", "rmse_m", "delta1", "shape_mae_m")
UNITS = {name: "m" if name.endswith("_m") or name == "sq_rel" else "1"
         for name in STANDARD + SHAPE}


def measure(prediction, truth):
    p, z = np.asarray(prediction, dtype="float64"), np.asarray(truth, dtype="float64")
    error = p - z
    ratio = np.maximum(p / z, z / p)
    return dict(
        absolute_mae_m=float(np.abs(error).mean()),
        shape_mae_m=float(np.abs((p-p.mean())-(z-z.mean())).mean()),
        mean_depth_mae_m=float(abs(p.mean()-z.mean())),
        abs_rel=float((np.abs(error) / z).mean()),
        sq_rel=float((error**2 / z).mean()),
        rmse_m=float(np.sqrt((error**2).mean())),
        rmse_log=float(np.sqrt(((np.log(p)-np.log(z))**2).mean())),
        **{f"delta{k}": float((ratio < 1.25**k).mean()) for k in (1, 2, 3)},
    )
