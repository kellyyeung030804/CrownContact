import numpy as np
from numba import njit


def tree(x, t):
    c = x[t].mean(1)
    nodes = []
    order = []

    def split(ix):
        k = len(nodes)
        nodes.append(None)
        if len(ix) <= 5:
            nodes[k] = (-1 - len(order), len(ix))
            order.extend(ix)
        else:
            a = c[ix]
            ix = ix[a[:, np.ptp(a, 0).argmax()].argsort()]
            h = len(ix) // 2
            nodes[k] = (split(ix[:h]), split(ix[h:]))
        return k

    split(np.arange(len(c)))
    return np.array(nodes, np.int32), np.array(order, np.int32)


@njit(inline="always")
def box(b, i, x, y, z):
    u = max(0.0, b[i, 0] - x, x - b[i, 3])
    v = max(0.0, b[i, 1] - y, y - b[i, 4])
    w = max(0.0, b[i, 2] - z, z - b[i, 5])
    return u * u + v * v + w * w


@njit(inline="always")
def edge(x, y, z, u, v, w):
    s = min(1.0, max(0.0, (x * u + y * v + z * w) / (u * u + v * v + w * w + 1e-100)))
    return (x - s * u) ** 2 + (y - s * v) ** 2 + (z - s * w) ** 2


@njit(cache=True, nogil=True)
def query(X, T, N, O, P, F):
    """Nearest triangle via bounding boxes. Columns: distance, normal dot product, signed offset, upper normal Z, vertical ray hit."""
    b = np.empty((len(N), 6))
    tri = np.empty((len(T), 13))
    for k in range(len(N) - 1, -1, -1):
        i, j = N[k, 0], N[k, 1]
        if i >= 0:
            for h in range(3):
                b[k, h] = min(b[i, h], b[j, h])
                b[k, h + 3] = max(b[i, h + 3], b[j, h + 3])
        else:
            for h in range(3):
                b[k, h] = 1e50
                b[k, h + 3] = -1e50
            for l in range(-1 - i, -1 - i + j):
                r = O[l]
                a, c, d = T[r, 0], T[r, 1], T[r, 2]
                for h in range(3):
                    m = X[a, h]
                    u = X[c, h]
                    v = X[d, h]
                    b[k, h] = min(b[k, h], m, u, v)
                    b[k, h + 3] = max(b[k, h + 3], m, u, v)
                    tri[l, h] = m
                    tri[l, h + 3] = u - m
                    tri[l, h + 6] = v - m
                u, v, w = tri[l, 3], tri[l, 4], tri[l, 5]
                s, t, q = tri[l, 6], tri[l, 7], tri[l, 8]
                A = v * q - w * t
                B = w * s - u * q
                C = u * t - v * s
                D = np.sqrt(A * A + B * B + C * C) + 1e-100
                tri[l, 9] = A / D
                tri[l, 10] = B / D
                tri[l, 11] = C / D
                tri[l, 12] = D
    out = np.empty((len(P), 5))
    stack = np.empty(100, np.int32)
    for r in range(len(P)):
        x, y, z = P[r, 0], P[r, 1], P[r, 2]
        best = 1e50
        idx = 2147483647
        stack[0] = 0
        top = 1
        while top:
            top -= 1
            k = stack[top]
            if box(b, k, x, y, z) > best + 1e-14:
                continue
            i, j = N[k, 0], N[k, 1]
            if i >= 0:
                a1 = box(b, i, x, y, z)
                a2 = box(b, j, x, y, z)
                if a1 < a2:
                    i, j = j, i
                    a1, a2 = a2, a1
                if a1 <= best + 1e-14:
                    stack[top] = i
                    top += 1
                if a2 <= best + 1e-14:
                    stack[top] = j
                    top += 1
            else:
                for l in range(-1 - i, -1 - i + j):
                    a = x - tri[l, 0]
                    c = y - tri[l, 1]
                    d = z - tri[l, 2]
                    A, B, C = tri[l, 9], tri[l, 10], tri[l, 11]
                    e = a * A + c * B + d * C
                    if e * e > best + 1e-14:
                        continue
                    u, v, w = tri[l, 3], tri[l, 4], tri[l, 5]
                    s, t, q = tri[l, 6], tri[l, 7], tri[l, 8]
                    h = (c * q - d * t) * A + (d * s - a * q) * B + (a * t - c * s) * C
                    f = (v * d - w * c) * A + (w * a - u * d) * B + (u * c - v * a) * C
                    if h >= 0 and f >= 0 and h + f <= tri[l, 12] and tri[l, 12] > 1e-15:
                        dd = e * e
                    else:
                        dd = min(
                            edge(a, c, d, u, v, w),
                            edge(a, c, d, s, t, q),
                            edge(a - u, c - v, d - w, s - u, t - v, q - w),
                        )
                    if dd < best - 1e-14 or (abs(dd - best) <= 1e-14 and O[l] < idx):
                        best = dd
                        idx = O[l]
                        out[r, 1] = A * F[r, 0] + B * F[r, 1] + C * F[r, 2]
                        out[r, 2] = e
                        out[r, 3] = C
        out[r, 0] = np.sqrt(best)
        out[r, 4] = 0.0
        if out[r, 1] < -0.5 and out[r, 2] < 0 and out[r, 3] < -0.25 and best > 0.0001:
            stack[0] = 0
            top = 1
            while top:
                top -= 1
                k = stack[top]
                if (
                    x < b[k, 0]
                    or x > b[k, 3]
                    or y < b[k, 1]
                    or y > b[k, 4]
                    or z < b[k, 2]
                ):
                    continue
                i, j = N[k, 0], N[k, 1]
                if i >= 0:
                    stack[top] = i
                    stack[top + 1] = j
                    top += 2
                    continue
                for l in range(-1 - i, -1 - i + j):
                    if tri[l, 11] >= -1e-10:
                        continue
                    a = x - tri[l, 0]
                    c = y - tri[l, 1]
                    u, v, w = tri[l, 3], tri[l, 4], tri[l, 5]
                    s, t, q = tri[l, 6], tri[l, 7], tri[l, 8]
                    den = u * t - v * s
                    if den == 0:
                        continue
                    h = (a * t - c * s) / den
                    f = (u * c - v * a) / den
                    if (
                        h >= 0
                        and f >= 0
                        and h + f <= 1
                        and tri[l, 2] + h * w + f * q < z
                    ):
                        out[r, 4] = 1.0
                        top = 0
                        break
    return out


def sample(x, t):
    """Sample upward-facing lower vertices with one third of each incident face area."""
    x, i = np.unique(x, axis=0, return_inverse=True)
    t = i.ravel()[t]
    a, b, c = x[t].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    d = np.linalg.norm(n, axis=1)
    ok = n[:, 2] > 0.25 * d
    ix = t[ok].ravel()
    w = np.bincount(ix, np.repeat(d[ok] / 6, 3), len(x))
    f = np.column_stack([np.bincount(ix, np.repeat(y, 3), len(x)) for y in n[ok].T])
    j = w > 0
    return x[j], f[j] / np.linalg.norm(f[j], axis=1)[:, None], w[j]


def masks(q, p, x, tau=0.2):
    """Return inclusive contact and penetration flags for the lower samples."""
    d, dot, sign, z, ray = q.T
    face = dot < -0.5
    inside = (
        (p[:, :2] >= x[:, :2].min(0) - 0.3) & (p[:, :2] <= x[:, :2].max(0) + 0.3)
    ).all(1)
    pen = face & (sign < 0) & (z < -0.25) & (d > 0.01) & inside & (ray > 0)
    return (face & (d < tau)) | pen, pen
