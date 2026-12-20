import tempfile
from pathlib import Path
import unittest
import numpy as np
from macfit import MenuRanker


class MenuTests(unittest.TestCase):
    def test_normal_equations(self):
        x = [["Wait", "Build road", "Build port"], ["Build port", "Wait"]]
        y = [[0, 1, 2], [4, 1]]
        a = MenuRanker().fit(x, y)
        # Independent stacked least squares with explicit centering matrices.
        c = np.eye(3) - np.ones((3, 3)) / 3
        d = np.eye(2) - np.ones((2, 2)) / 2
        rows = np.array([[0, 0, 0, 1], [1, 0, 1, 0], [1, 1, 0, 0]])
        design = np.vstack([c @ rows, d @ rows[[2, 0]], np.eye(4)])
        rhs = np.concatenate([c @ y[0], d @ y[1], np.zeros(4)])
        np.testing.assert_allclose(
            list(a.weights.values()), np.linalg.lstsq(design, rhs, rcond=None)[0]
        )
        b = MenuRanker().fit([m[::-1] for m in x], [[9, 8, 7], [2, 5]])
        np.testing.assert_allclose(a.scores(x[0]), b.scores(x[0]))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "menu.json"
            a.save(p)
            self.assertEqual(a.scores(x[0]), MenuRanker.load(p).scores(x[0]))

    def test_validation(self):
        for y in ([], [[1]], [[1, np.nan]], [[1, 2], [1, 2]]):
            with self.assertRaises(ValueError):
                MenuRanker().fit([["A", "B"]], y)
        with self.assertRaises(ValueError):
            MenuRanker().fit([["A", ""]], [[1, 2]])
