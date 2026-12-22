"""All distances in mm. All coordinates must already be registered."""

import numpy as np
from .grid import fast
from .surface import sample, masks, query, tree


def read(path):
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    readers = {
        ".stl": vtk.vtkSTLReader,
        ".obj": vtk.vtkOBJReader,
        ".vtp": vtk.vtkXMLPolyDataReader,
    }
    if not path.is_file() or path.suffix.lower() not in readers:
        raise ValueError("Expected an existing STL, OBJ or VTP mesh")
    reader = readers[path.suffix.lower()]()
    reader.SetFileName(str(path.resolve()))
    tri = vtk.vtkTriangleFilter()
    tri.SetInputConnection(reader.GetOutputPort())
    tri.Update()
    mesh = tri.GetOutput()
    if not mesh.GetNumberOfPolys():
        raise ValueError("No triangles")
    x = vtk_to_numpy(mesh.GetPoints().GetData()).astype(float)
    t = (
        vtk_to_numpy(mesh.GetPolys().GetConnectivityArray())
        .reshape(-1, 3)
        .astype(np.int64)
    )
    if not np.isfinite(x).all() or t.min() < 0 or t.max() >= len(x):
        raise ValueError("Invalid coordinates or indices")
    a, b, c = x[t].transpose(1, 0, 2)
    t = t[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-15]
    if not len(t):
        raise ValueError("No nondegenerate triangles")
    return x, t


def height(mesh, origin, step, n, lower=False):
    x, t = mesh
    if lower:
        x = x.copy()
        x[:, 2] *= -1
        return -fast(x, t, origin, step, n)
    return fast(x, t, origin, step, n)


def grid_rows(z, lo, roi, origin, step, n, tau):
    idx = np.flatnonzero(roi & np.isfinite(z) & np.isfinite(lo))
    xy = np.column_stack(np.unravel_index(idx, (n, n))) * step + origin
    gap = z[idx] - lo[idx]
    return (
        np.column_stack(
            (xy, z[idx], gap, np.full(len(idx), step**2), gap <= tau, gap < 0)
        ),
        idx,
    )


def surface_rows(upper, lower, tau):
    p, f, w = sample(*lower)
    if not len(p):
        raise ValueError("No upward lower faces. Verify mesh orientation.")
    x, t = upper
    q = query(x, t, *tree(x, t), p, f)
    contact, pen = masks(q, p, x, tau)
    return np.column_stack((p, np.where(pen, -q[:, 0], q[:, 0]), w, contact, pen))


def summarize(rows):
    w = rows[:, 4]
    c = rows[:, 5] > 0
    p = rows[:, 6] > 0
    depth = -rows[p, 3]
    area = w[p].sum()
    volume = w[p] @ depth
    return [
        len(rows),
        c.sum(),
        p.sum(),
        w[c].sum(),
        area,
        volume,
        volume / area if area else 0,
        depth.max(initial=0.0),
    ]
