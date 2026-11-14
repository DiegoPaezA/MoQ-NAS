"""Reference directions of MoQ-NAS for M = 2, 3, 4 (characterisation of the
current engine; a change here is a change of method and must be deliberate)."""
import unittest

import numpy as np

from scripts.benchmarks.direction_geometry import geometry


class DirectionGeometry(unittest.TestCase):
    def test_das_dennis_directions_are_valid_and_cover_the_axes(self):
        for M in (2, 3, 4):
            for Nq in (3, 4, 5, 6, 8, 10):
                g = geometry(M, Nq)
                D = np.asarray(g["directions"])
                self.assertEqual(len(D), Nq)
                self.assertTrue(g["distinct"], (M, Nq))
                self.assertTrue(np.all(D >= 0) and np.allclose(D.sum(axis=1), 1.0, atol=1e-3), (M, Nq))
                self.assertEqual(g["axes_covered"], min(M, Nq), (M, Nq))
                self.assertEqual(g["individuals_per_direction"], [1] * Nq)

    def test_base_configuration_is_deterministic_and_documented(self):
        expected = {
            2: [[0.0, 1.0], [1.0, 0.0], [0.25, 0.75], [0.75, 0.25], [0.5, 0.5]],
            3: [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.5, 0.0]],
            4: [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0],
                [0.5, 0.0, 0.5, 0.0]],
        }
        for M, dirs in expected.items():
            self.assertEqual(geometry(M, 5)["directions"], dirs, M)
            self.assertEqual(geometry(M, 5)["directions"], geometry(M, 5)["directions"])
        # with M >= 3 and Nq = 5 no direction weighs every objective
        self.assertEqual(geometry(3, 5)["interior"], 0)
        self.assertEqual(geometry(4, 5)["interior"], 0)


if __name__ == "__main__":
    unittest.main()
