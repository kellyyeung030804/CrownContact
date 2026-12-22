import numpy as np
from numba import njit


@njit(nogil=True, cache=True)
def fast(x, t, o, step, N):
    """Minimum Z by triangle interpolation. Flat index = x_index * N + y_index."""
    z = np.full(N * N, np.inf)
    for a, b, c in t:
        p = (x[a, 0] - o[0]) / step
        q = (x[a, 1] - o[1]) / step
        r = (x[b, 0] - o[0]) / step
        s = (x[b, 1] - o[1]) / step
        h = (x[c, 0] - o[0]) / step
        k = (x[c, 1] - o[1]) / step
        u = r - p
        v = s - q
        w = h - p
        y = k - q
        det = u * y - v * w
        if det == 0:
            continue
        for i in range(
            max(0, int(np.ceil(min(p, r, h)))), min(N, int(np.floor(max(p, r, h))) + 1)
        ):
            for j in range(
                max(0, int(np.ceil(min(q, s, k)))),
                min(N, int(np.floor(max(q, s, k))) + 1),
            ):
                l = ((i - p) * y - (j - q) * w) / det
                m = ((j - q) * u - (i - p) * v) / det
                if l >= 0 and m >= 0 and l + m <= 1:
                    z[i * N + j] = min(
                        z[i * N + j],
                        x[a, 2] + l * (x[b, 2] - x[a, 2]) + m * (x[c, 2] - x[a, 2]),
                    )
    return z
