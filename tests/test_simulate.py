import contextlib
import io
import json
import random
import statistics
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import prepare_data  # noqa: E402
import simulate as simulate_module  # noqa: E402
from simulate import (call_service_s, check_versus, choose_policies,  # noqa: E402
                      choose_programs, load_programs, mean_ci, parse_mix,
                      parse_predictions, plas_thresholds, read_predictions, ready_tau,
                      resolve_predict_s, run_experiment, simulate, write_predictions)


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

    def test_no_policy_interrupts_a_running_call(self):
        # B arrives while A runs, and every rule but FCFS would rank B first.
        a = program(0.0, (0.0, 5.0, 50, 50, {"m": 5.0}))
        b = program(1.0, (0.0, 1.0, 10, 10, {"m": 1.0}))
        for policy in ("fcfs", "plas", "ssjf", "ssjf-noisy", "step:m", "static:m", "once:m",
                       "oracle"):
            with self.subTest(policy):
                self.assertEqual(simulate([a, b], policy, 1, [0.5]), [5.0, 6.0])

    def test_plas_runs_the_program_with_less_service_when_a_slot_frees(self):
        # A has used 3 s when it returns at 4, so B (no service yet) goes first.
        programs = [program(0.0, (0.0, 3.0), (1.0, 1.0)), program(3.0, (0.0, 2.0)),
                    program(3.5, (0.0, 1.0))]
        self.assertEqual(simulate(programs, "plas", 1, [2.5]), [7.0, 5.0, 6.0])

    def test_plas_is_fcfs_within_a_queue_level(self):
        # Both are in the lowest-service level, so the one ready first runs first.
        programs = [program(0.0, (0.0, 1.0)), program(0.2, (0.0, 2.0)), program(0.1, (0.0, 2.0))]
        self.assertEqual(simulate(programs, "plas", 1, [0.5]), [1.0, 5.0, 3.0])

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

    def test_once_policy_never_updates_the_first_prediction(self):
        # A is predicted at 4 and has run 3 s when B (predicted 2) and C (2.5) are waiting.
        # Counting down leaves A at 1, so A's last call would go before B and C.
        # The plain prediction still says 4, so both go before A.
        a = program(0.0, (0.0, 3.0, 0, 0, {"m": 4.0}), (0.0, 1.0, 0, 0, {"m": 1.0}))
        b = program(1.0, (0.0, 2.0, 0, 0, {"m": 2.0}))
        c = program(1.0, (0.0, 2.0, 0, 0, {"m": 2.5}))
        self.assertEqual(simulate([a, b, c], "once:m", 1), [8.0, 5.0, 7.0])
        self.assertEqual(simulate([a, b, c], "static:m", 1), [4.0, 6.0, 8.0])

    def test_once_pays_for_one_prediction(self):
        programs = [program(0.0, (0.0, 1.0, 0, 0, {"m": 2.0}), (2.0, 1.0, 0, 0, {"m": 1.0}))]
        self.assertAlmostEqual(simulate(programs, "once:m", 1, predict_s={"m": 0.5})[0], 4.5)

    def test_observer_sees_each_real_choice_and_every_rule_s_ranking(self):
        # One slot. At 0, A, B, and C wait: a choice. A runs to 3 and waits 10 s.
        # At 3, B and C wait: a choice. At 5, only C waits: no choice.
        a = program(0.0, (0.0, 3.0, 30, 30, {"m": 9.0}), (10.0, 1.0, 10, 10, {"m": 1.0}))
        b = program(0.0, (0.0, 2.0, 20, 20, {"m": 5.0}))
        c = program(0.0, (0.0, 1.0, 10, 10, {"m": 7.0}))
        seen = []
        finish = simulate([a, b, c], "fcfs", 1, [2.5], observe=lambda waiting, rank: seen.append(
            (sorted(waiting), [rank("oracle", p) for p in sorted(waiting)],
             [rank("once:m", p) for p in sorted(waiting)])))
        self.assertEqual(seen, [([0, 1, 2], [4.0, 2.0, 1.0], [9.0, 5.0, 7.0]),
                                ([1, 2], [2.0, 1.0], [5.0, 7.0])])
        self.assertEqual(finish, simulate([a, b, c], "fcfs", 1, [2.5]))  # observing changes nothing

    def test_observer_leaves_out_running_calls_and_full_servers(self):
        # Two slots. A (10 s) and B (1 s) start at 0 with nothing waiting. C, D, and E
        # arrive at 0.5 while both slots are full: no choice. At 1, B's slot must pick
        # among C, D, and E while A still runs. At 2 and 3, fewer are waiting.
        programs = [program(0.0, (0.0, 10.0)), program(0.0, (0.0, 1.0)),
                    *(program(0.5, (0.0, 1.0)) for _ in range(3))]
        seen = []
        simulate(programs, "fcfs", 2, observe=lambda waiting, rank: seen.append(sorted(waiting)))
        self.assertEqual(seen, [[2, 3, 4], [3, 4]])

    def test_ready_tau_uses_fcfs_waiting_lines_and_every_nth_choice(self):
        # FCFS offers {A, B, C}, where m is right on 2 of 3 pairs (tau 1/3), and then
        # {B, C}, where m is backwards (tau -1). Another policy would offer other lines.
        programs = [program(0.0, (0.0, 3.0, 3, 3, {"m": 3.0})),
                    program(0.0, (0.0, 2.0, 2, 2, {"m": 1.0})),
                    program(0.0, (0.0, 1.0, 1, 1, {"m": 2.0}))]
        self.assertAlmostEqual(ready_tau(programs, ["fcfs", "step:m"], 1, [], 1)["step:m"], -1 / 3)
        self.assertAlmostEqual(ready_tau(programs, ["fcfs", "step:m"], 1, [], 2)["step:m"], 1 / 3)

    def test_ready_tau_scores_each_rule_on_the_same_waiting_lines(self):
        pool = [program(0.0, (0.0, float(s), s, s, {"good": float(s), "bad": -float(s)}))
                for s in (9, 1, 5, 3)]
        args = Namespace(loads=["batch"], policies=["fcfs", "plas", "ssjf", "step:good", "step:bad",
                                                    "oracle"],
                         trials=2, programs=4, slots=1, seed=1, plas_base_s=2.0, plas_ratio=2.0,
                         plas_levels=8, predict_s={}, versus=[], mix=None, ready_tau=1)
        tau = {row["policy"]: row["ready_tau"] for row in run_experiment(pool, args)}
        for policy, expected in {"ssjf": 1.0, "step:good": 1.0, "oracle": 1.0, "step:bad": -1.0,
                                 "plas": 0.0}.items():  # plas sees no difference, so no order
            with self.subTest(policy):
                self.assertAlmostEqual(tau[policy], expected)
        self.assertIsNone(tau["fcfs"])  # FCFS ranks by waiting time, not by work

    def test_confidence_interval_uses_the_exact_t_value_for_its_trials(self):
        # 20 trials have 19 degrees of freedom: t = 2.0930, not the 2.131 for 15.
        values = [float(i % 2) for i in range(20)]
        mean, half_width = mean_ci(values)
        self.assertAlmostEqual(mean, 0.5)
        self.assertAlmostEqual(half_width, 2.0930240544 * statistics.stdev(values) / 20 ** 0.5)
        self.assertEqual(mean_ci([3.0]), (3.0, None))

    def test_mix_sets_how_many_tasks_come_from_each_type(self):
        pool = [{"subset": s, "calls": [], "id": (s, i)} for s in "ab" for i in range(30)]
        chosen = choose_programs(random.Random(1), pool, 20, {"a": 1, "b": 3})
        self.assertEqual([sum(p["subset"] == s for p in chosen) for s in "ab"], [5, 15])
        self.assertEqual(len({p["id"] for p in chosen}), 20)
        self.assertEqual(chosen, choose_programs(random.Random(1), pool, 20, {"a": 1, "b": 3}))
        self.assertNotEqual([p["subset"] for p in chosen], ["a"] * 5 + ["b"] * 15)  # shuffled

    def test_mix_counts_always_add_up(self):
        pool = [{"subset": s, "calls": []} for s in "abc" for _ in range(10)]
        for count in (1, 7, 10):
            chosen = choose_programs(random.Random(1), pool, count, {"a": 1, "b": 1, "c": 1})
            self.assertEqual(len(chosen), count)

    def test_mix_fails_clearly_when_a_type_runs_out_or_is_unknown(self):
        pool = [{"subset": "a", "calls": []}] * 5
        for mix in ({"a": 1, "b": 1}, {"b": 1}, {"a": 1000, "b": 1}):  # the last rounds b to 0
            with self.subTest(mix), self.assertRaises(SystemExit):
                choose_programs(random.Random(1), pool, 4, mix)
        with self.assertRaises(SystemExit):
            choose_programs(random.Random(1), pool, 6, {"a": 1})

    def test_without_a_mix_tasks_are_drawn_from_the_whole_pool(self):
        pool = [{"subset": "a", "calls": [], "id": i} for i in range(10)]
        self.assertEqual(choose_programs(random.Random(3), pool, 4, None),
                         random.Random(3).sample(pool, 4))

    def test_mix_needs_a_name_and_a_positive_share(self):
        self.assertEqual(parse_mix(["a=1", "b=2.5"]), {"a": 1.0, "b": 2.5})
        self.assertIsNone(parse_mix([]))
        for items in (["a"], ["=1"], ["a=x"], ["a=0"], ["a=-1"], ["a=nan"], ["a=inf"],
                      ["a=1", "a=2"]):
            with self.subTest(items), self.assertRaises(SystemExit):
                parse_mix(items)

    def test_prediction_time_is_charged_every_step_or_once(self):
        programs = [program(0.0, (0.0, 1.0, 0, 0, {"m": 2.0}), (2.0, 1.0, 0, 0, {"m": 1.0}))]
        cost = {"m": 0.5}
        self.assertAlmostEqual(simulate(programs, "fcfs", 1, predict_s=cost)[0], 4.0)
        self.assertAlmostEqual(simulate(programs, "static:m", 1, predict_s=cost)[0], 4.5)
        self.assertAlmostEqual(simulate(programs, "step:m", 1, predict_s=cost)[0], 5.0)

    def test_prediction_time_does_not_hold_a_slot(self):
        # Both predictions finish at 0.5, so the one slot is busy from 0.5 to 2.5.
        a = program(0.0, (0.0, 1.0, 0, 0, {"m": 1.0}))
        b = program(0.0, (0.0, 1.0, 0, 0, {"m": 2.0}))
        self.assertEqual(simulate([a, b], "step:m", 1, predict_s={"m": 0.5}), [1.5, 2.5])

    def test_predictions_file_keeps_its_prediction_time(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "m.parquet"
            write_predictions(path, {"call_id": ["c"], "pred_remaining_service_s": [3.0]}, 0.25)
            self.assertEqual(read_predictions(path), ({"c": 3.0}, 0.25))

    def test_predictions_file_without_a_time_reports_none(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.parquet"
            pq.write_table(pa.table({"call_id": ["c"], "pred_remaining_service_s": [3.0]}), path)
            self.assertEqual(read_predictions(path), ({"c": 3.0}, None))

    def test_prediction_time_must_be_known_and_valid(self):
        self.assertEqual(resolve_predict_s({"m": 0.2}, []), {"m": 0.2})
        self.assertEqual(resolve_predict_s({"m": None}, ["m=0.1"]), {"m": 0.1})
        for measured, overrides in [({"m": None}, []), ({"m": 0.2}, ["x=1"]),
                                    ({"m": 0.2}, ["m=-1"]), ({"m": 0.2}, ["m=abc"]),
                                    ({"m": 0.2}, ["m=nan"]), ({"m": float("nan")}, []),
                                    ({"m": -1.0}, []), ({"m": float("inf")}, [])]:
            with self.subTest(overrides), self.assertRaises(SystemExit):
                resolve_predict_s(measured, overrides)

    def test_results_compare_each_policy_with_every_named_policy(self):
        pool = [program(0.0, (0.0, float(s), s, s)) for s in (9, 1, 5, 3)]
        args = Namespace(loads=["batch"], policies=["fcfs", "ssjf", "oracle"], trials=2,
                         programs=4, slots=1, seed=1, plas_base_s=2.0, plas_ratio=2.0,
                         plas_levels=8, predict_s={}, versus=["fcfs", "ssjf"], mix=None, ready_tau=0)
        rows = {row["policy"]: row for row in run_experiment(pool, args)}
        self.assertEqual({p: set(row["versus"]) for p, row in rows.items()},
                         {"fcfs": {"ssjf"}, "ssjf": {"fcfs"}, "oracle": {"fcfs", "ssjf"}})
        for policy, row in rows.items():
            for other, difference in row["versus"].items():
                self.assertAlmostEqual(
                    difference["mean_s"],
                    row["mean_response_s"] - rows[other]["mean_response_s"])
                self.assertIsNotNone(difference["ci95_s"])

    def test_versus_must_be_a_policy_being_run(self):
        self.assertEqual(check_versus(["ssjf"], ["fcfs", "ssjf"]), ["ssjf"])
        with self.assertRaises(SystemExit):
            check_versus(["static:m"], ["fcfs"])

    def test_versus_defaults_to_fcfs_only_if_it_is_being_run(self):
        self.assertEqual(check_versus(None, ["fcfs", "ssjf"]), ["fcfs"])
        self.assertEqual(check_versus(None, ["ssjf"]), [])

    def test_each_policy_runs_once_even_if_listed_twice(self):
        self.assertEqual(choose_policies(["fcfs", "step:m", "fcfs"], ["m"]),
                         ["fcfs", "step:m", "static:m", "once:m"])

    def test_policies_must_exist(self):
        for policies in (["nope"], ["step:m"], ["step:"], ["once:m"], ["once:"]):
            with self.subTest(policies), self.assertRaises(SystemExit):
                choose_policies(policies, [])

    def test_predictions_need_a_unique_name_and_a_file(self):
        self.assertEqual(parse_predictions(["a=x.parquet", "b=y=z"]), {"a": "x.parquet", "b": "y=z"})
        for items in (["=x"], ["x"], ["a="], ["a=x", "a=y"]):
            with self.subTest(items), self.assertRaises(SystemExit):
                parse_predictions(items)

    def test_comparison_range_pairs_the_same_trials(self):
        pool = [program(0.0, (0.0, float(s), s, s)) for s in (9, 1, 5, 3, 7, 2)]
        args = Namespace(loads=["batch"], policies=["fcfs", "ssjf"], trials=4, programs=3,
                         slots=1, seed=1, plas_base_s=2.0, plas_ratio=2.0, plas_levels=8,
                         predict_s={}, versus=["fcfs"], mix=None, ready_tau=0)
        row = run_experiment(pool, args)[1]
        differences = []
        for trial in range(4):
            chosen = random.Random(f"1:batch:{trial}").sample(pool, 3)
            means = [statistics.fmean(simulate(chosen, p, 1)) for p in ("ssjf", "fcfs")]
            differences.append(means[0] - means[1])
        mean, ci = mean_ci(differences)
        self.assertAlmostEqual(row["versus"]["fcfs"]["mean_s"], mean)
        self.assertAlmostEqual(row["versus"]["fcfs"]["ci95_s"], ci)

    def test_experiment_charges_prediction_time(self):
        pool = [program(0.0, (0.0, 1.0, 0, 0, {"m": 1.0}))]
        args = Namespace(loads=["batch"], policies=["step:m"], trials=1, programs=1, slots=1,
                         seed=1, plas_base_s=2.0, plas_ratio=2.0, plas_levels=8,
                         predict_s={"m": 4.0}, versus=[], mix=None, ready_tau=0)
        self.assertAlmostEqual(run_experiment(pool, args)[0]["mean_response_s"], 5.0)

    def test_command_line_charges_the_given_prediction_time(self):
        scripts = Path(simulate_module.__file__).parent
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            subprocess.run([sys.executable, str(scripts / "make_demo_data.py"),
                            str(folder / "raw")], check=True, capture_output=True)
            with contextlib.redirect_stderr(io.StringIO()):
                prepare_data.run(folder / "raw", folder / "processed")
            calls = [c["call_id"] for p in load_programs(folder / "processed")[0]
                     for c in p["calls"]]
            write_predictions(folder / "m.parquet", {
                "call_id": calls, "pred_remaining_service_s": [1.0] * len(calls)}, 0.0)

            def run(*extra):
                output = folder / f"{len(list(folder.iterdir()))}.json"
                done = subprocess.run(
                    [sys.executable, str(scripts / "simulate.py"), str(folder / "processed"),
                     "--predictions", f"m={folder / 'm.parquet'}", "--policies", "fcfs",
                     "--loads", "batch", "--trials", "2", "--output", str(output), *extra],
                    capture_output=True, text=True)
                return done, json.loads(output.read_text()) if output.exists() else None

            def step(result):
                return next(r["mean_response_s"] for r in result["results"]
                            if r["policy"] == "step:m")

            free, slow = run()[1], run("--predict-latency", "m=100")[1]
            self.assertGreaterEqual(step(slow) - step(free), 100.0)
            first = load_programs(folder / "processed")[0][0]["program_id"]
            (folder / "only.txt").write_text(first + "\n")
            self.assertEqual(run("--only", str(folder / "only.txt"))[1]["programs_available"], 1)
            (folder / "none.txt").write_text("nothing\n")
            self.assertIsNone(run("--only", str(folder / "none.txt"))[1])
            done, result = run("--versus", "plas")
            self.assertIsNone(result)
            self.assertIn("not being run", done.stderr)

    def test_unknown_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            simulate([program(0.0, (0.0, 1.0))], "step:", 1)

    def test_slots_run_calls_concurrently(self):
        programs = [program(0.0, (0.0, 4.0)), program(0.0, (0.0, 4.0))]
        self.assertEqual(simulate(programs, "fcfs", 2), [4.0, 4.0])

    def test_prefix_cache_charges_only_new_context(self):
        call = {"context_tokens": 1000, "new_context_tokens": 200, "output_tokens": 50}
        self.assertAlmostEqual(call_service_s(call, 100.0, 10.0), 15.0)
        self.assertAlmostEqual(call_service_s(call, 100.0, 10.0, prefix_cache=True), 7.0)

    def test_thresholds_are_geometric(self):
        self.assertEqual(plas_thresholds(2.0, 2.0, 4), [2.0, 4.0, 8.0])


if __name__ == "__main__":
    unittest.main()
