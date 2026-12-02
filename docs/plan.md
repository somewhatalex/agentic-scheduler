# Work plan (Dec 2 to Dec 17, 2026)

**Due dates:** poster Dec 9 (marked "TBD" on the course page); report and code Dec 17, 1:00 PM.

## Goal

Answer one question: **does updating the prediction after every step make tasks
finish sooner than predicting once, or than ranking by work already done?**
The answer must count the time spent predicting.

## Where we are

- **Built:** data processing; the simulator and baselines; three predictors
  (average by step, boosted trees, trees + text); our scheduler; "predict once,
  then count down"; prediction time; and perfect information without interrupting.
- **Not built:** BERT, real SSJF, plain "predict once," scores by step, and tests
  on unseen data.
- **Outside the proposal:** trees + text uses word counts. It does not replace BERT.

## Approach

We considered three ways to test the idea:

| Choice | Good | Bad |
| --- | --- | --- |
| Simulate only | Fastest | Model speeds stay guesses |
| **Simulate, then a small speed check (chosen)** | Same results, plus measured speeds | Some extra time |
| Only a few live agent runs | Real timing | Too few to train on; wide error ranges |

All main results come from the dataset, replayed in the simulator. Model runs
only measure reading and writing speed. They cannot measure tool delays, because
the dataset has saved tool answers, not working tools.

## Rules for every result

1. **One task is one whole conversation.** This matches the simulator.
2. **"Time left" means model time left.** Leave out time in line and time in tools.
   Use the simulator's own timing formula, including its estimate for tool-call text.
3. **Never interrupt a running step.** Our scheduler picks only when a slot is free.
   Compare it to perfect information *without* interrupting (table below).
4. **Split before cutting.** A task is in only one of train, validation, or test.
5. **Schedule test tasks only.** Every scheduler gets the same tasks, arrivals,
   and tool delays.
6. **Call all times simulated.**

## Before the poster

| Date | Work | Done when |
| --- | --- | --- |
| Done | **Merge PR #1 and PR #2.** | On `main` |
| Dec 3 | **Push, review, and merge the fair-comparison branch.** | It is on `main` |
| Dec 2-3 | **Get a random sample:** all 5,968 search tasks, plus 20,000 from each other file. | About 4,200 complete test tasks (estimate) |
| Done | **Make the labels:** model time left and tool calls left, at every step. | Time left at step 1 equals the simulator's total model time |
| Done; retrain on the new sample | **Train two predictors:** average by step, and boosted trees. Use log(1+y); use Huber loss for the trees. | Both run on validation data; time per guess is saved |
| Part done: by step and by data type are left | **Score them:** mean absolute error, RMSLE, and Kendall's tau-b among ready tasks. Average within a task first. | One table, by step and by data type |
| Part done: plain predict once is left | **Add three schedulers:** ours, predict once, and predict once then count down. Add perfect information without interrupting. | Small hand-checked tests pass |
| Dec 6-7, again on the new sample | **Run everything:** all at once, and 80%, 90%, and 95% busy; 20 or more trials. Include prediction time. | Results with paired 95% ranges |
| Dec 8 | **Finish the poster.** | Poster is ready |

Pick test tasks at random, in the dataset's real mix (71% tool calling, 28%
customer service, 1% search).

**Minimum for the poster:** boosted trees, our scheduler, predict once, FCFS, and
Agentix-style, at 95% busy and all at once.

## Before the report

1. **Measure model speed.** Use a GPU if we get one. If not, use a Mac and say so.
   Rerun the results with those speeds.
2. **Train BERT** for our predictor, and for a real SSJF baseline.
3. **Test on unseen data:** hold out customer-service domains, then all of search.
4. **Use better tool delays:** sample them from measured agent traces, as the
   proposal says. Then try other values.
5. **Compare two rankings:** model time left, and total time left including tools.
6. **Report work done against work left** for each data type.
7. **Run the full dataset,** as the milestone report promised. The simulator loads
   every event into memory, so this may need a rewrite. If we use a sample, say why.
8. **Update the docs:** add the detailed metrics, TRAIL, and ELIS, and fix the
   perfect-information sentence (below).
9. **Write the 8-page report** and the step-by-step README.

## In the proposal, but last in line

- Testing on SWE-smith without training on it.
- Falling back to work already done when a task has little history.
- The 1B LoRA model ("if time permits" in the proposal).

## Scope

Only do what the proposal brings up, including its detailed metrics section. No
other predictors (such as linear regression). For Agentix we use our own version
of its rule and say so.

## What we know so far

These are simulated, from 2,769 test tasks and 20 trials. Full tables are in the
README.

- **Guessing every step beats guessing once:** -79.5 ± 14.9 s (-6.2%) all at
  once, and -3.7 ± 1.7 s (-3.6%) at 95% busy. At 80% busy it is
  about 0.3%.
- **Ours beats Agentix-style:** -618.0 ± 10.0 s (-33.9%) all at once, and -21.3 ± 8.0 s (-17.4%) at 95%
  busy.
- **The slowest tasks are less clear:** at 95% busy, our p95 time is 348 s. That
  beats Agentix-style (609 s) but not perfect SSJF (335 s).
- **Perfect SSJF is close to us when busy:** ours is 1.8% faster at 95% busy, tied
  at 90%, and 13.3% faster all at once.
- **Prediction time is tiny for trees** (0.055 ms). BERT still has to be measured.
- **The milestone report needs two fixes.** Perfect information could interrupt for
  free, and SSJF kept its slot when a task's next step was ready at once. With both
  fixed, perfect information saves 52% all at once and 29% at 95% busy (it was 33%),
  on the first 1,500 rows of each file.
- **Guessed speeds did not change the order.** We tried four model speeds and two
  tool delays (20 trials each), before these fixes and without our predictor. That
  code is not in this repo, so rerun it before using it.
- **Light load will not show a benefit.** At 50% busy, perfect information saves
  under 1%.

## Risks

| Risk | What we do |
| --- | --- |
| Predictions are poor | Report it. Finding that updates do not help is still an answer |
| No GPU arrives | Use Mac speeds, and say what they cannot prove |
| BERT is too slow to train | Use a smaller version or fewer tasks, and say so |
| Time runs out | Finish the poster minimum first |

## Still to decide

- Who owns each row.
- Whether the Nov 13 GPU session produced results.
- Whether the Utah storage was rebuilt.
