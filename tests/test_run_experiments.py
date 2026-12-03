import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_experiments import best_cutoff, score_programs, share_of_fcfs  # noqa: E402


def rows(**means):
    """rows(batch=(fcfs, plas), ...)"""
    return [{"load": load, "policy": policy, "mean_response_s": mean}
            for load, pair in means.items() for policy, mean in zip(("fcfs", "plas"), pair)]


class ScoringSomePrograms(unittest.TestCase):
    def test_only_the_listed_programs_count(self):
        program_of = {"a1": "a", "a2": "a", "b1": "b", "c1": "c"}
        table = {"call_id": ["a1", "a2", "b1", "c1"], "remaining_service_s": [4.0, 2.0, 1.0, 9.0],
                 "pred_remaining_service_s": [5.0, 3.0, 1.0, 900.0]}
        score = score_programs(table, program_of, {"a", "b"})
        self.assertEqual(score["examples"], 3)
        self.assertAlmostEqual(score["mae"], 0.5)  # a is off by 1 on both calls, b by 0
        self.assertAlmostEqual(score["kendall_tau_b"], 1.0)


class ChoosingTheCutoff(unittest.TestCase):
    def test_every_load_counts_the_same(self):
        # 90% and 50% of FCFS average to 70%, whatever the size of the times.
        self.assertAlmostEqual(share_of_fcfs(rows(a=(1000, 900), b=(10, 5))), 0.7)

    def test_the_lowest_share_wins_and_ties_go_to_the_smaller_cutoff(self):
        self.assertEqual(best_cutoff({"2": 0.95, "4": 0.90, "8": 0.92}), "4")
        self.assertEqual(best_cutoff({"16": 0.9, "8": 0.9, "32": 0.95}), "8")


if __name__ == "__main__":
    unittest.main()
