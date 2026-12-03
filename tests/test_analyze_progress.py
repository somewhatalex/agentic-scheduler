import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from analyze_progress import progress  # noqa: E402


def task(subset, steps):
    """One example before each step: (subset, steps done, steps left)."""
    return [(subset, done, steps - done) for done in range(steps)]


class Progress(unittest.TestCase):
    def test_tasks_of_one_length_have_fewer_steps_left_as_they_go(self):
        result = progress(task("a", 5) * 3)["a"]
        self.assertAlmostEqual(result["spearman"], -1.0)
        self.assertEqual(result["examples"], 15)
        self.assertEqual([p["mean_steps_left"] for p in result["by_steps_done"]], [5, 4, 3, 2, 1])

    def test_mixed_lengths_can_make_steps_done_a_sign_of_more_to_come(self):
        # Many one-step tasks and one long task: tasks that got far have more left.
        result = progress(task("a", 1) * 50 + task("a", 12))["a"]
        self.assertGreater(result["spearman"], 0.3)

    def test_each_type_is_scored_alone_and_small_groups_are_left_out(self):
        result = progress(task("a", 3) * 4 + task("b", 6) + task("b", 2) * 4, smallest=4)
        self.assertEqual([p["steps_done"] for p in result["a"]["by_steps_done"]], [0, 1, 2])
        self.assertEqual([(p["steps_done"], p["examples"]) for p in result["b"]["by_steps_done"]],
                         [(0, 5), (1, 5)])

    def test_a_type_that_never_varies_has_no_correlation(self):
        self.assertIsNone(progress(task("a", 1) * 3)["a"]["spearman"])


if __name__ == "__main__":
    unittest.main()
