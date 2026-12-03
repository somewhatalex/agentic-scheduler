# Work plan (Dec 2 to Dec 17, 2026)

**Due dates:** poster Dec 9 (marked "TBD" on the course page); report and code Dec 17, 1:00 PM.

## Goal

Answer one question: **does updating the prediction after every step make tasks
finish sooner than predicting once, or than ranking by work already done?**
The answer must count the time spent predicting.

## Where we are

- **Built:** data processing; the simulator and baselines; three predictors
  (average by step, boosted trees, trees + text); our scheduler; "predict once,
  then count down"; plain "predict once"; the real data mix; scores by step, data type,
  and waiting line; prediction time; and perfect information without interrupting.
  Also: tests on unseen topics and search, other tool delays, and steps done against steps left.
- **Not built:** the full dataset, ranking by total time with tools, and the fallback.
- **Skipped for now (Dec 2 decision):** BERT and a trained SSJF. We use two stand-in SSJFs.
  The proposal promised BERT, and the milestone report promised a BERT-based SSJF, so the
  report must say they were not done.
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
3. **Never interrupt a running step.** This goes for every scheduler. Each one picks
   only when a slot is free.
4. **Split before cutting.** A task is in only one of train, validation, or test.
5. **Schedule test tasks only.** Every scheduler gets the same tasks, arrivals,
   and tool delays.
6. **Call all times simulated.**

## Before the poster

| Date | Work | Done when |
| --- | --- | --- |
| Done | **Merge PR #1 and PR #2.** | On `main` |
| Done | **Merge the fair-comparison branch and the measured speeds (PR #3 to #5).** | On `main` |
| Not planned | **Get a random sample.** A spot check found the first 12,000 rows of each file similar to the rest, so we keep them. | 2,769 test tasks |
| Done | **Make the labels:** model time left and tool calls left, at every step. | Time left at step 1 equals the simulator's total model time |
| Done | **Train two predictors:** average by step, and boosted trees. Use log(1+y); use Huber loss for the trees. | Both run on validation data; time per guess is saved |
| Done | **Score them:** mean absolute error, RMSLE, and Kendall's tau-b among ready tasks. Average within a task first. | One table, by step and by data type |
| Done | **Add three schedulers:** ours, predict once, and predict once then count down. Add perfect information without interrupting. | Small hand-checked tests pass |
| Done with the current sample and the real mix | **Run everything:** all at once, and 80%, 90%, and 95% busy; 20 or more trials. Include prediction time. | Results with paired 95% ranges |
| Dec 8 | **Finish the poster.** | Poster is ready |

Pick test tasks at random, in the dataset's real mix (71% tool calling, 28%
customer service, 1% search).

**Minimum for the poster:** boosted trees, our scheduler, predict once, FCFS, and
Agentix-style, at 95% busy and all at once.

## Before the report

1. **Measure model speed.** Done on an old GPU, and the results are rerun. A newer GPU
   with real serving software would be better.
2. **BERT and a trained SSJF:** skipped for now. Say so in the report.
3. **Test on unseen data:** done. New topics work; unseen search fails.
4. **Use better tool delays:** other values are done. Real traces are still missing.
5. **Compare two rankings:** model time left, and total time left including tools.
6. **Report work done against work left** for each data type: done.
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

These are simulated, with the real data mix, at the measured speeds, without the prefix cache. Full tables are in
[results.md](results.md).

- **Guessing every step beats guessing once:** 13.3% less time at 95% busy, and
  16.8% against guessing once and counting down.
- **Almost all of the gain over countdown comes from tool-calling tasks.**
- **Ours beats Agentix-style** (tuned) by 6.1% and SSJF (true lengths) by 5.5% at 95% busy.
  SSJF wins when all tasks are customer service.
- **Unseen kinds of tasks:** new customer-service topics work, but unseen search fails.
- **Slower tools shrink the lead.** At 60 s per tool, ours ties SSJF.
- **Our old sample hid the gain.** It had 20% search tasks, and the real dataset has about 1%.
- **Prediction time is tiny for trees.** BERT is skipped for now.
- **The milestone report needs two fixes.** Perfect information could interrupt for free,
  and SSJF kept its slot when a task's next step was ready at once.
- **Tool delays are still guesses.** The new timing data has only model speeds.

## Risks

| Risk | What we do |
| --- | --- |
| Predictions are poor | Report it. Finding that updates do not help is still an answer |
| No GPU arrives | Use Mac speeds, and say what they cannot prove |
| No trained SSJF or BERT | Use the stand-ins, and say so |
| Time runs out | Finish the poster minimum first |

## Still to decide

- Who owns each row.
- Whether the Nov 13 GPU session produced results.
- Whether the Utah storage was rebuilt.
