import unittest
import numpy as np
from crowncontact.analysis import surface_rows, grid_rows, height, summarize
from crowncontact.surface import masks


def sheet(z, up=True):
    x = np.array([[0, 0, z], [1, 0, z], [1, 1, z], [0, 1, z]], float)
    t = np.array([[0, 1, 2], [0, 2, 3]], np.int64)
    return x, t if up else t[:, ::-1].copy()


class Geometry(unittest.TestCase):
    def test_planes(self):
        for z, c, p in [
            (0.3, 0, 0),
            (0.1, 4, 0),
            (0, 4, 0),
            (-0.005, 4, 0),
            (-0.4, 4, 4),
        ]:
            with self.subTest(z=z):
                r = surface_rows(sheet(z, False), sheet(0), 0.2)
                s = summarize(r)
                self.assertEqual(s[1:3], [c, p])
                self.assertAlmostEqual(s[3], float(c > 0))
                self.assertAlmostEqual(s[5], 0.4 if p else 0.0)

    def test_wrong_orientation(self):
        self.assertFalse(surface_rows(sheet(0.1), sheet(0), 0.2)[:, 5].any())
        with self.assertRaises(ValueError):
            surface_rows(sheet(0.1), sheet(0, False), 0.2)

    def test_ray_and_threshold(self):
        q = np.array(
            [[0.3, -1, -0.3, -1, 0], [0.2, -1, 0.2, -1, 0], [0.01, -1, -0.01, -1, 1]]
        )
        c, p = masks(q, np.zeros((3, 3)), sheet(0)[0])
        self.assertEqual(c.tolist(), [False, False, True])
        self.assertFalse(p.any())

    def test_grid(self):
        z = np.array([0.2, 0.201, -0.3, np.inf])
        r, idx = grid_rows(z, np.zeros(4), np.ones(4, bool), np.zeros(2), 0.12, 2, 0.2)
        self.assertEqual(idx.tolist(), [0, 1, 2])
        self.assertEqual(r[:, 5].tolist(), [1, 0, 1])
        self.assertAlmostEqual(summarize(r)[5], 0.3 * 0.12**2)

    def test_envelope(self):
        x, t = sheet(1)
        mesh = (np.vstack([x, x + np.array([0, 0, 1])]), np.vstack([t, t + 4]))
        for lower in (True, False):
            z = height(mesh, np.zeros(2), 0.5, 4, lower).reshape(4, 4)
            self.assertTrue((z[:3, :3] == 1 + int(lower)).all())
            self.assertFalse(np.isfinite(z[3]).any())
