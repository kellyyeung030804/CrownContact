"""Synthetic curved sheets only. No clinical geometry."""

import sys, subprocess
from pathlib import Path
import numpy as np


def generate(root):
    root.mkdir(parents=True, exist_ok=False)
    x, y = np.mgrid[-6:6:61j, -6:6:61j]
    for name, offset in [("upper", 0), ("mip", -1), ("lop", 1)]:
        z = (
            0.03 * (x * x + y * y)
            if not offset
            else 0.23 - 0.04 * ((x - offset * 2) ** 2 + y * y)
        )
        with (root / (name + ".obj")).open("w") as f:
            for p in zip(x.flat, y.flat, z.flat):
                print("v", *p, file=f)
            for i in range(60):
                for j in range(60):
                    a = i * 61 + j + 1
                    for face in [(a, a + 61, a + 62), (a, a + 62, a + 1)]:
                        print("f", *(face if offset else face[::-1]), file=f)


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "demo-output")
    generate(root)
    for method in ["grid", "surface"]:
        cmd = [
            sys.executable,
            "-m",
            "crowncontact",
            "--method",
            method,
            "--out",
            str(root / method),
        ]
        for name in ["upper", "mip", "lop"]:
            cmd += ["--" + name, str(root / (name + ".obj"))]
        if method == "grid":
            cmd += ["--reference", str(root / "upper.obj")]
        subprocess.run(cmd, check=True)
