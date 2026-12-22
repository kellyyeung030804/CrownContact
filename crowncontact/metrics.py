"""Ten individual measurements on a common antagonist grid."""

import csv
import numpy as np
from scipy.spatial.distance import cdist

FIELDS = (
    "Ea",
    "Ed",
    "Eo",
    "recall",
    "precision",
    "dice",
    "mean_depth_mm",
    "max_depth_mm",
    "penetration_mm2",
    "estimated_mm3",
)


def distribution(points, ref, test):
    """Euclidean W1 between equal-mass samples, divided by the ROI diagonal."""
    from ot import emd2

    scale = np.linalg.norm(np.ptp(points, axis=0))
    if scale == 0:
        return np.nan
    a, b = points[ref], points[test]
    if len(a) * len(b) > 25000000:
        raise ValueError("Dense transport matrix too large. Use a coarser common grid.")
    cost = cdist(a, b)
    distance, log = emd2(
        np.full(len(a), 1.0 / len(a)),
        np.full(len(b), 1.0 / len(b)),
        cost,
        numItermax=5000000,
        log=True,
    )
    if log.get("warning"):
        raise RuntimeError(log["warning"])
    return float(distance) / scale


def measure(points, reference_gap, test_gap, cell_area, tau):
    """Use lower XYZ at all shared evaluation sites. Infinity denotes no upper coverage."""
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("No valid evaluation grid")
    ref = reference_gap <= tau
    test = test_gap <= tau
    a, b, i = int(ref.sum()), int(test.sum()), int((ref & test).sum())
    if a == 0:
        scores = [np.nan, np.nan, np.nan, np.nan, 0.0 if b else np.nan, np.nan]
    elif b == 0:
        scores = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    else:
        dice = 2 * i / (a + b)
        scores = [
            abs(a - b) / max(a, b),
            distribution(points, ref, test),
            1 - dice,
            i / a,
            i / b,
            dice,
        ]
    depth = -test_gap[test_gap < 0]
    return scores + [
        depth.mean() if depth.size else 0.0,
        depth.max(initial=0.0),
        depth.size * cell_area,
        depth.sum() * cell_area,
    ]


def write_metrics(path, heights, lowers, roi, origin, step, n, tau):
    """Compare each candidate to the reference separately at both poses."""
    with path.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["model", "pose", *FIELDS])
        for pose, lower in zip(("MIP", "LOP"), lowers):
            ids = np.flatnonzero(roi & np.isfinite(lower))
            xy = np.column_stack(np.unravel_index(ids, (n, n))) * step + origin
            points = np.column_stack((xy, lower[ids]))
            ref = heights["Reference"][ids] - lower[ids]
            for name, z in heights.items():
                if name == "Reference":
                    continue
                values = measure(points, ref, z[ids] - lower[ids], step**2, tau)
                writer.writerow(
                    [name, pose, *["" if np.isnan(v) else v for v in values]]
                )
