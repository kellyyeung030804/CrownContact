"""Analytical examples on invented coordinates only."""

import unittest
import numpy as np
from crowncontact.metrics import measure


class Metrics(unittest.TestCase):
    def evaluate(self, ref, test):
        xyz = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0]])
        return measure(xyz, np.asarray(ref), np.asarray(test), 0.25, 0.2)

    def test_partial_overlap_and_depth(self):
        values = self.evaluate([0, 0.2, 1], [1, -0.1, -0.3])
        np.testing.assert_allclose(
            values, [0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.2, 0.3, 0.5, 0.1]
        )

    def test_unequal_areas(self):
        values = self.evaluate([0, 0, 1], [0, 1, 1])
        np.testing.assert_allclose(
            values, [0.5, 0.25, 1 / 3, 0.5, 1, 2 / 3, 0, 0, 0, 0]
        )

    def test_missing_reference_contacts(self):
        for test, precision in [([1, 1, 1], np.nan), ([0, 1, 1], 0)]:
            np.testing.assert_allclose(
                self.evaluate([1, 1, 1], test)[:6],
                [np.nan, np.nan, np.nan, np.nan, precision, np.nan],
                equal_nan=True,
            )

    def test_no_candidate_contacts(self):
        np.testing.assert_allclose(
            self.evaluate([0, 0, 1], [1, 1, np.inf]), [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
        )

    def test_identity(self):
        np.testing.assert_allclose(
            self.evaluate([0.2, 0, 1], [0.2, 0, 1]), [0, 0, 0, 1, 1, 1, 0, 0, 0, 0]
        )
