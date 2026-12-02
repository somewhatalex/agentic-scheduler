import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from train_predictors import median_call_s  # noqa: E402


class PredictionTime(unittest.TestCase):
    def test_median_call_s_times_one_input_at_a_time(self):
        seen = []
        self.assertGreaterEqual(median_call_s(seen.append, [1, 2, 3]), 0.0)
        self.assertEqual(seen[-3:], [1, 2, 3])  # an untimed warm-up may come first

    def test_median_call_s_measures_real_time(self):
        import time

        self.assertGreaterEqual(median_call_s(lambda _: time.sleep(0.01), [1, 2, 3]), 0.009)


if __name__ == "__main__":
    unittest.main()
