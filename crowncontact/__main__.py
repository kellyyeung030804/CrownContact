import argparse, csv
from pathlib import Path
import numpy as np
from .analysis import read, height, grid_rows, surface_rows, summarize
from .plot import panel, render, scatter


def main():
    parser = argparse.ArgumentParser(
        description="Map registered occlusal surfaces in mm"
    )
    for key in ["upper", "mip", "lop", "out", "reference", "comparison"]:
        parser.add_argument(
            "--" + key, type=Path, required=key not in ("reference", "comparison")
        )
    parser.add_argument("--method", choices=["grid", "surface"], default="grid")
    parser.add_argument("--tau", type=float, default=0.2)
    parser.add_argument("--step", type=float, default=0.12)
    parser.add_argument("--size", type=int, default=160)
    parser.add_argument("--smooth", action="store_true")
    a = parser.parse_args()
    if not (
        np.isfinite(a.step)
        and a.step > 0
        and np.isfinite(a.tau)
        and a.tau > 0
        and 2 <= a.size <= 400
    ):
        parser.error("Require positive finite tau and step, size 2..400")
    if a.method == "surface" and a.smooth:
        parser.error("Smoothing is only for grid maps")
    crowns = {
        k: read(v)
        for k, v in [
            ("Reference", a.reference),
            ("Upper", a.upper),
            ("Comparison", a.comparison),
        ]
        if v
    }
    jaws = [read(a.mip), read(a.lop)]
    n = a.size
    o = crowns["Upper"][0].mean(0)[:2] - n * a.step / 2
    if a.method == "grid":
        z = {k: height(v, o, a.step, n) for k, v in crowns.items()}
        roi = np.isfinite(z["Upper"]) | np.isfinite(z.get("Reference", z["Upper"]))
        lo = [height(v, o, a.step, n, True) for v in jaws]
        if any(
            np.isfinite(v.reshape(n, n)[[0, -1]]).any()
            or np.isfinite(v.reshape(n, n)[:, [0, -1]]).any()
            for v in z.values()
        ):
            print("Warning: crown reaches grid border. Check coverage.")
    a.out.mkdir(parents=True, exist_ok=False)
    panels = []
    with (a.out / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            "method,model,pose,samples,contacts,penetrations,contact_mm2,penetration_mm2,estimated_mm3,mean_depth_mm,max_depth_mm".split(
                ","
            )
        )
        for name, mesh in crowns.items():
            maps = []
            rows = []
            for j, pose in enumerate(["MIP", "LOP"]):
                if a.method == "grid":
                    r, idx = grid_rows(z[name], lo[j], roi, o, a.step, n, a.tau)
                    for flag in (5, 6):
                        mask = np.zeros(n * n, bool)
                        mask[idx] = r[:, flag]
                        maps.append(mask)
                else:
                    r = surface_rows(mesh, jaws[j], a.tau)
                if not len(r):
                    raise ValueError(
                        "No common samples. Check registration and grid size."
                    )
                rows.append(r)
                writer.writerow([a.method, name, pose, *summarize(r)])
                np.savetxt(
                    a.out / f"{name}_{pose}.csv",
                    r,
                    delimiter=",",
                    header="x_mm,y_mm,z_mm,signed_distance_mm,weight_mm2,contact,penetration",
                    comments="",
                    fmt=["%.12g"] * 5 + ["%d"] * 2,
                )
            if a.method == "grid":
                panels.append((name, panel(mesh, o, a.step, n, maps, a.smooth)))
            else:
                scatter(rows, a.out / f"{name}_lower.png")
    if a.method == "grid" and a.reference:
        from .metrics import write_metrics

        write_metrics(a.out / "metrics.csv", z, lo, roi, o, a.step, n, a.tau)
    if panels:
        render(panels, a.out / "upper.png", a.step, n)


if __name__ == "__main__":
    main()
