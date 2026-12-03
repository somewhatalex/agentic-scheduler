# Fair Scheduler Comparison Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the scheduler comparison fair: same slot rules, and prediction time counted.

**Architecture:** `simulate()` gets two new options: `preempt` (off by default) and `predict_s` (seconds per guess). `train_predictors.py` measures the time per guess and saves it inside each predictions file. `simulate.py` reads and charges it automatically.

**Tech Stack:** Python 3.10+, pyarrow, numpy, LightGBM, scikit-learn, unittest.

**Spec:** `docs/plan.md`

## Global Constraints

- Only do what the proposal brings up. No new predictors or policies.
- Never interrupt a running step (our scheduler, guess-once, and perfect information). Agentix-style keeps interrupting, because its rule needs it.
- Call all times simulated.
- Output paths must be new. Do not commit anything in `data/`.

## Later change

After these tasks, we turned interruptions off for every scheduler, including
Agentix-style, and removed `--preempt`. The text below shows the original plan.

## Decisions

- **When prediction time is charged:** after the tool answers and before the step joins the line. It does not use a server spot, because the predictor runs on a CPU.
- **How often:** every step for `step:NAME`; first step only for `static:NAME`.
- **How it is measured:** median time for one row on one CPU thread, timed for the model-time predictor only. Building the progress features is not timed.
- **Many tasks at once:** guesses do not wait for each other.
- **SSJF stand-ins:** no charge, since they have no predictor. This favors SSJF.

## Review Focus

- A step that is ready at once after the last one must be ranked again (Task 1).
- An old predictions file with no saved time must stop with a clear error, not count as 0 (Task 3).
- A `--predict-latency` name that matches no predictions file must be an error (Task 3).
- A negative or non-number prediction time must be an error (Task 3).
- A `--versus` policy that is not being run must be an error (Task 4).

---

### Task 1: A finished step gives up its slot

**Files:** Modify `scripts/simulate.py` (`simulate`). Test `tests/test_simulate.py`.

**Interfaces:** Produces: no signature change.

- [ ] **Step 1: Write the failing test** `test_finished_call_gives_up_its_slot_even_if_the_next_is_ready`

```python
a = program(0.0, (0.0, 1.0, 10, 10), (0.0, 5.0, 500, 500))
b = program(0.5, (0.0, 1.0, 100, 100))
self.assertEqual(simulate([a, b], "ssjf", 1), [7.0, 2.0])
```

- [ ] **Step 2: Run it.** `python -m unittest tests.test_simulate -v`. Expected: FAIL, `[6.0, 7.0] != [7.0, 2.0]`.
- [ ] **Step 3: Fix:** remove a program from `holding` when its call finishes.
- [ ] **Step 4: Run all tests.** Expected: PASS.
- [ ] **Step 5: Commit.**

### Task 2: No interrupting by default

**Files:** Modify `scripts/simulate.py` (`simulate`, `run_experiment`, `main`, docstring). Test `tests/test_simulate.py`.

**Interfaces:** Produces `simulate(programs, policy, slots, thresholds=(), *, preempt=False)` and a `--preempt` flag. `preempt` affects only `step:`, `static:`, and `oracle`.

- [ ] **Step 1: Write the failing test** `test_prediction_policies_interrupt_only_when_asked`

```python
a = program(0.0, (0.0, 5.0, 0, 0, {"m": 5.0}))
b = program(1.0, (0.0, 1.0, 0, 0, {"m": 1.0}))
for policy in ("step:m", "static:m", "oracle"):
    self.assertEqual(simulate([a, b], policy, 1), [5.0, 6.0])
    self.assertEqual(simulate([a, b], policy, 1, preempt=True), [6.0, 2.0])
```

- [ ] **Step 2: Run it.** Expected: FAIL (first assertion gives `[6.0, 2.0]`).
- [ ] **Step 3: Implement.** Without `preempt`, these policies rank running programs first, as SSJF does.
- [ ] **Step 4: Run all tests.** Expected: PASS.
- [ ] **Step 5: Commit.**

### Task 3: Count prediction time

**Files:** Modify `scripts/simulate.py`, `scripts/train_predictors.py`. Test `tests/test_simulate.py`, create `tests/test_train_predictors.py`.

**Interfaces:**
- `simulate(..., *, preempt=False, predict_s=None)`; `predict_s` maps predictor name to seconds. Missing names cost 0.
- `write_predictions(path, columns: dict, predict_s: float) -> None` in `simulate.py`; saves the time in the Parquet schema metadata as `predict_s`.
- `read_predictions(path) -> (dict[call_id, seconds], predict_s or None)`.
- `resolve_predict_s(measured: dict, overrides: list[str]) -> dict` applies `NAME=SECONDS` overrides.
- `median_call_s(predict, inputs) -> float` in `train_predictors.py`.
- New flag `--predict-latency NAME=SECONDS ...`.

- [ ] **Step 1: Write the failing tests**

```python
# test_prediction_time_is_charged_every_step_or_once
p = [program(0.0, (0.0, 1.0, 0, 0, {"m": 2.0}), (2.0, 1.0, 0, 0, {"m": 1.0}))]
cost = {"m": 0.5}
self.assertAlmostEqual(simulate(p, "fcfs", 1, predict_s=cost)[0], 4.0)
self.assertAlmostEqual(simulate(p, "static:m", 1, predict_s=cost)[0], 4.5)
self.assertAlmostEqual(simulate(p, "step:m", 1, predict_s=cost)[0], 5.0)

# test_prediction_time_does_not_hold_a_slot
a = program(0.0, (0.0, 1.0, 0, 0, {"m": 1.0}))
b = program(0.0, (0.0, 1.0, 0, 0, {"m": 2.0}))
self.assertEqual(simulate([a, b], "step:m", 1, predict_s={"m": 0.5}), [1.5, 2.5])

# test_predictions_file_keeps_its_prediction_time (temporary directory)
write_predictions(path, {"call_id": ["c"], "pred_remaining_service_s": [3.0]}, 0.25)
self.assertEqual(read_predictions(path), ({"c": 3.0}, 0.25))

# test_prediction_time_must_be_known_and_valid
self.assertEqual(resolve_predict_s({"m": 0.2}, []), {"m": 0.2})
self.assertEqual(resolve_predict_s({"m": None}, ["m=0.1"]), {"m": 0.1})
for measured, overrides in [({"m": None}, []), ({"m": 0.2}, ["x=1"]),
                            ({"m": 0.2}, ["m=-1"]), ({"m": 0.2}, ["m=abc"])]:
    with self.assertRaises(SystemExit):
        resolve_predict_s(measured, overrides)

# tests/test_train_predictors.py: test_median_call_s_times_one_input_at_a_time
seen = []
self.assertGreaterEqual(median_call_s(seen.append, [1, 2, 3]), 0.0)
self.assertEqual(seen[-3:], [1, 2, 3])  # an untimed warm-up may come first
```

- [ ] **Step 2: Run them.** Expected: FAIL or ERROR because the names do not exist.
- [ ] **Step 3: Implement.** Time up to 200 test rows. For trees use one thread. For trees + text include TF-IDF and SVD of the request. Save `predict_s` in `metrics.json` too.
- [ ] **Step 4: Run all tests.** Expected: PASS.
- [ ] **Step 5: Commit.**

### Task 4: Compare any two schedulers directly

**Files:** Modify `scripts/simulate.py` (`run_experiment`, `main`). Test `tests/test_simulate.py`.

**Interfaces:** `--versus POLICY ...` (default `fcfs`). Each result row gets `versus: {policy: {"mean_s": float, "ci95_s": float | None}}`, replacing `mean_response_vs_fcfs_s` and `vs_fcfs_ci95_s`. `check_versus(versus, policies)` raises `SystemExit` for a policy not being run.

- [ ] **Step 1: Write the failing tests**

```python
# test_results_compare_each_policy_with_every_named_policy
# Two programs, 2 trials, load "batch", policies fcfs, oracle, ssjf; versus fcfs, ssjf.
# Every row except the named policy itself has both keys; each mean_s equals the
# difference of the two rows' mean_response_s (assertAlmostEqual).

# test_versus_must_be_a_policy_being_run
with self.assertRaises(SystemExit):
    check_versus(["static:m"], ["fcfs"])
```

- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement** and print one column per `--versus` policy.
- [ ] **Step 4: Run all tests.** Expected: PASS.
- [ ] **Step 5: Commit.**

### Task 5: Rerun and update the docs

**Files:** Modify `README.md`, `docs/baseline.md`, `docs/plan.md`. Update the artifact page.

- [ ] **Step 1: Retrain and rerun** on the 29,968-conversation slice: `--split test --trials 20 --loads batch 0.8 0.9 0.95 --versus fcfs static:gbt ssjf`, with and without `--preempt`.
- [ ] **Step 2: Update numbers.** README and `docs/baseline.md` get the new rules and results. Say which old numbers changed and why. Add the Mac `libomp` note to the README.
- [ ] **Step 3: Update** `docs/plan.md` (what is built now) and the page (status and results).
- [ ] **Step 4: Run all tests,** and check every number in the docs against the saved results.
- [ ] **Step 5: Commit.** Then ask for a fresh review of the whole branch.
