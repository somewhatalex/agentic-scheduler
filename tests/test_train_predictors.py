import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np  # noqa: E402

from train_predictors import fit_gbt, fit_step_mean, median_call_s  # noqa: E402

try:
    import lightgbm  # noqa: F401
    HAS_LIGHTGBM = True
except (ImportError, OSError):  # for example, a Mac without libomp
    HAS_LIGHTGBM = False


class PredictionTime(unittest.TestCase):
    def test_median_call_s_times_one_input_at_a_time(self):
        seen = []
        self.assertGreaterEqual(median_call_s(seen.append, [1, 2, 3]), 0.0)
        self.assertEqual(seen[-3:], [1, 2, 3])  # an untimed warm-up may come first

    def test_median_call_s_measures_real_time(self):
        import time

        self.assertGreaterEqual(median_call_s(lambda _: time.sleep(0.01), [1, 2, 3]), 0.009)


class OnePredictionMatchesTheTable(unittest.TestCase):
    """The timed one-row prediction must be the one the scheduler would use."""

    def setUp(self):
        rng = np.random.default_rng(0)
        self.extra = rng.normal(size=(600, 2))
        X = np.column_stack([rng.integers(0, 6, 600), rng.integers(0, 3, 600)]).astype(float)
        self.data = {"features": ["program_step_index", "last_tool_name"], "X": X,
                     "y": np.exp(X[:, 0] / 2 + self.extra[:, 0])}
        self.train = np.arange(600) < 400
        self.validation = ~self.train

    def check(self, predictions, predict_one):
        for row in (0, 5, 450, 599):
            self.assertAlmostEqual(float(predict_one(row)), float(predictions[row]))

    def test_step_mean(self):
        self.check(*fit_step_mean(self.data, "y", self.train))

    @unittest.skipUnless(HAS_LIGHTGBM, "LightGBM does not load here")
    def test_trees(self):
        predictions, _, _, predict_one = fit_gbt(self.data, "y", self.train, self.validation, 0)
        self.check(predictions, predict_one)

    @unittest.skipUnless(HAS_LIGHTGBM, "LightGBM does not load here")
    def test_trees_with_text(self):
        predictions, _, _, predict_one = fit_gbt(
            self.data, "y", self.train, self.validation, 0, extra=self.extra,
            embed=lambda row: self.extra[row:row + 1])
        self.check(predictions, predict_one)


if __name__ == "__main__":
    unittest.main()
