import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from simulate import plas_thresholds, simulate  # noqa: E402


def program(arrival, *calls):
    return {"arrival": arrival, "calls": list(calls)}


class Simulate(unittest.TestCase):
    def test_single_program_takes_its_service_plus_waits(self):
        programs = [program(3.0, (0.0, 2.0), (5.0, 1.0))]
        for policy in ("fcfs", "plas", "oracle"):
            self.assertAlmostEqual(simulate(programs, policy, 1, [1.0])[0], 11.0)

    def test_fcfs_runs_calls_in_ready_order(self):
        programs = [program(0.0, (0.0, 10.0)), program(1.0, (0.0, 1.0))]
        self.assertEqual(simulate(programs, "fcfs", 1), [10.0, 11.0])

    def test_plas_preempts_a_program_that_left_the_top_queue(self):
        programs = [program(0.0, (0.0, 10.0)), program(1.0, (0.0, 0.4))]
        # The long program crosses the 0.5 s threshold before the short one arrives.
        finish = simulate(programs, "plas", 1, [0.5])
        self.assertAlmostEqual(finish[1], 1.4)
        self.assertAlmostEqual(finish[0], 10.4)

    def test_plas_is_fcfs_within_a_queue_level(self):
        # The newcomer also crosses 0.5 s, then waits behind the earlier program.
        programs = [program(0.0, (0.0, 10.0)), program(1.0, (0.0, 1.0))]
        finish = simulate(programs, "plas", 1, [0.5])
        self.assertAlmostEqual(finish[0], 10.5)
        self.assertAlmostEqual(finish[1], 11.0)

    def test_plas_counts_service_across_calls_of_a_program(self):
        # A's second call is short, but A has already used 3 s, so newcomer B goes first.
        programs = [program(0.0, (0.0, 3.0), (2.0, 1.0)), program(5.0, (0.0, 2.0))]
        finish = simulate(programs, "plas", 1, [2.5])
        self.assertAlmostEqual(finish[1], 7.0)
        self.assertAlmostEqual(finish[0], 8.0)

    def test_external_wait_releases_the_slot(self):
        programs = [program(0.0, (0.0, 1.0), (10.0, 1.0)), program(0.0, (0.0, 4.0))]
        finish = simulate(programs, "fcfs", 1)
        self.assertAlmostEqual(finish[1], 5.0)
        self.assertAlmostEqual(finish[0], 12.0)

    def test_oracle_runs_the_shortest_remaining_program_first(self):
        programs = [program(0.0, (0.0, 5.0)), program(0.0, (0.0, 1.0), (0.0, 1.0))]
        self.assertEqual(simulate(programs, "oracle", 1), [7.0, 2.0])

    def test_ssjf_runs_the_shortest_predicted_call_without_preemption(self):
        # Items 2 and 3 are the predicted output lengths for ssjf and ssjf-noisy.
        programs = [program(0.0, (0.0, 5.0, 500, 10)), program(0.0, (0.0, 1.0, 100, 900)),
                    program(0.5, (0.0, 0.2, 20, 20))]
        # The 1 s call starts first and is not preempted by the later, shorter one.
        self.assertEqual(simulate(programs, "ssjf", 1), [6.2, 1.0, 1.2])
        # With wrong predictions the long call goes first.
        self.assertEqual(simulate(programs, "ssjf-noisy", 1), [5.0, 6.2, 5.2])

    def test_ssjf_ignores_program_history(self):
        # A has used far more service, but its next call is shorter, so it goes first.
        programs = [program(0.0, (0.0, 9.0, 900, 900), (0.0, 1.0, 10, 10)),
                    program(8.0, (0.0, 2.0, 50, 50))]
        self.assertEqual(simulate(programs, "ssjf", 1), [10.0, 12.0])

    def test_finished_call_gives_up_its_slot_even_if_the_next_is_ready(self):
        # A's second call is ready at once, but B is predicted shorter, so B goes next.
        a = program(0.0, (0.0, 1.0, 10, 10), (0.0, 5.0, 500, 500))
        b = program(0.5, (0.0, 1.0, 100, 100))
        self.assertEqual(simulate([a, b], "ssjf", 1), [7.0, 2.0])

    def test_step_policy_uses_the_prediction_made_before_each_call(self):
        # A looks long at arrival, but its second call is predicted to be nearly done.
        a = program(0.0, (0.0, 1.0, 0, 0, {"m": 9.0}), (0.0, 1.0, 0, 0, {"m": 1.0}))
        b = program(0.0, (0.0, 3.0, 0, 0, {"m": 3.0}))
        # B runs first; after A's first call, A's refreshed prediction would beat B,
        # but B is already done. A then finishes at 5.
        self.assertEqual(simulate([a, b], "step:m", 1), [5.0, 3.0])
        c = program(0.0, (0.0, 1.0, 0, 0, {"m": 2.0}), (0.0, 1.0, 0, 0, {"m": 1.0}))
        # C starts ahead of B (2 < 3) and stays ahead after its prediction refreshes.
        self.assertEqual(simulate([c, b], "step:m", 1), [2.0, 5.0])

    def test_static_policy_keeps_the_first_prediction(self):
        # A's first prediction (10) is never refreshed: it counts down to 9 after one
        # second of service, still above B's 3, so B goes before A's second call.
        a = program(0.0, (0.0, 1.0, 0, 0, {"m": 10.0}), (0.0, 1.0, 0, 0, {"m": 0.5}))
        b = program(1.0, (0.0, 3.0, 0, 0, {"m": 3.0}))
        self.assertEqual(simulate([a, b], "static:m", 1), [5.0, 4.0])
        # With the refreshed prediction (0.5), A's second call goes first.
        self.assertEqual(simulate([a, b], "step:m", 1), [2.0, 5.0])

    def test_prediction_policies_interrupt_only_when_asked(self):
        # B arrives while A runs and has less work left.
        a = program(0.0, (0.0, 5.0, 0, 0, {"m": 5.0}))
        b = program(1.0, (0.0, 1.0, 0, 0, {"m": 1.0}))
        for policy in ("step:m", "static:m", "oracle"):
            with self.subTest(policy):
                self.assertEqual(simulate([a, b], policy, 1), [5.0, 6.0])
                self.assertEqual(simulate([a, b], policy, 1, preempt=True), [6.0, 2.0])

    def test_unknown_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            simulate([program(0.0, (0.0, 1.0))], "step:", 1)

    def test_slots_run_calls_concurrently(self):
        programs = [program(0.0, (0.0, 4.0)), program(0.0, (0.0, 4.0))]
        self.assertEqual(simulate(programs, "fcfs", 2), [4.0, 4.0])

    def test_thresholds_are_geometric(self):
        self.assertEqual(plas_thresholds(2.0, 2.0, 4), [2.0, 4.0, 8.0])


if __name__ == "__main__":
    unittest.main()
