import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np  # noqa: E402

from train_predictors import (breakdown, fit_gbt, fit_step_mean, median_call_s,  # noqa: E402
                              step_group)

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


class ScoresByGroup(unittest.TestCase):
    def test_step_groups_count_from_one(self):
        self.assertEqual([step_group(i) for i in (0, 1, 4, 5, 9, 10, 40)],
                         ["1", "2", "5", "6-10", "6-10", "11+", "11+"])

    def test_each_group_is_scored_on_its_own_examples(self):
        truth = np.array([10.0, 20.0, 30.0, 1.0, 2.0])
        predicted = np.array([11.0, 22.0, 33.0, 2.0, 1.0])
        programs = np.array(["p", "q", "r", "p", "q"])
        scores = breakdown(truth, predicted, programs, np.array(["x", "x", "x", "y", "y"]))
        self.assertEqual({g: s["examples"] for g, s in scores.items()}, {"x": 3, "y": 2})
        self.assertAlmostEqual(scores["x"]["mae"], 2.0)
        self.assertAlmostEqual(scores["x"]["kendall_tau_b"], 1.0)
        self.assertAlmostEqual(scores["y"]["kendall_tau_b"], -1.0)

    def test_a_ranking_that_cannot_be_scored_is_none_not_nan(self):
        # The step mean gives every task at one step the same guess.
        scores = breakdown(np.array([1.0, 2.0]), np.array([5.0, 5.0]), np.array(["p", "q"]),
                           np.array(["x", "x"]))
        self.assertIsNone(scores["x"]["kendall_tau_b"])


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
