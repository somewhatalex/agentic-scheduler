# Results (Dec 2, 2026)

All times are **simulated seconds**. No agent model ran. Percentages say how much **less
time** tasks take with ours, "±" is a 95% range, and "tie" means too close to call. A
negative number means ours is slower.

## Main points

- **Guessing every step beats guessing once:** 25.0% less time all at once and 13.3% less at
  95% busy. Against guessing once and counting down, 25.1% and 16.8%.
- **Ours beats Agentix-style** by 6.1% at 95% busy, and **SSJF with true lengths** by 5.5%
  (2.5% with the cache).
- **Almost all of the gain over countdown comes from tool-calling tasks** (71% of the real mix).
- **It works on new customer-service topics, but fails on a whole new kind of task.** If the
  trees never saw search, ours takes 8.9% longer than first come, first served at 95% busy.
- **The lead shrinks as tools get slower.** At 60 s per tool, ours ties SSJF.
- **The mix matters.** Our sample has 20% search, and the real dataset has about 1%.

## Setup

- **Data:** the first 12,000 rows of each file (29,968 conversations, because search has
  only 5,968). A spot check found the first rows similar to the rest.
- **Real mix:** each trial has 356 tool-calling, 141 customer-service, and 3 search tasks,
  matching the full dataset's shares (71.3%, 28.1%, 0.6%).
- **Tasks:** 20 trials of 500 test tasks, drawn from 2,769. The unseen-task tests use fewer.
- **Server:** 8 slots. No scheduler interrupts a running step.
- **Speeds:** 275 tokens/s reading and 15 tokens/s writing ([speeds.md](speeds.md)). Trees are
  retrained for each speed setting.
- **Tool delays:** guesses, with a median of 1 s unless noted.
- **Prediction time:** counted, about 0.04 ms for the trees.
- **SSJF is a stand-in.** One version knows the true reply lengths. The other adds made-up
  errors. BERT and a trained SSJF are skipped for now.
- **"Ours + text" is an extra.** The proposal does not list it.
- **Agentix cutoffs** are tuned on validation tasks for every setting below.

## Real mix, no cache (main result)

![Average time to finish a task for each scheduler](figures/mean-time.png)

![Percent less time with ours than with each rival, by load](figures/gain-by-load.png)

Average time to finish a task:

| Load | FCFS | Agentix-style | SSJF, true lengths | SSJF, made-up errors | Once | Once + countdown | **Ours** | Ours + text | Perfect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 5,559.7 | 5,200.2 | 4,871.3 | 5,138.0 | 5,331.6 | 5,338.0 | 3,996.6 | 3,798.0 | 2,941.2 |
| 80% busy | 255.7 | 239.2 | 239.3 | 243.9 | 245.3 | 251.7 | 234.7 | 234.7 | 230.1 |
| 90% busy | 325.0 | 276.4 | 275.9 | 286.6 | 286.5 | 296.3 | 264.3 | 263.7 | 250.8 |
| 95% busy | 377.9 | 302.8 | 300.8 | 315.2 | 327.9 | 341.4 | 284.2 | 282.0 | 263.6 |

Less time with ours:

| Load | Guess once | Once + countdown | Agentix-style | SSJF, true lengths | SSJF, made-up errors |
| --- | --- | --- | --- | --- | --- |
| All at once | 25.0% ± 2.0 | 25.1% ± 2.1 | 23.1% ± 0.4 | 18.0% ± 1.5 | 22.2% ± 1.2 |
| 80% busy | 4.3% ± 1.9 | 6.7% ± 2.6 | 1.9% ± 0.6 | 1.9% ± 1.0 | 3.8% ± 1.6 |
| 90% busy | 7.8% ± 2.3 | 10.8% ± 2.9 | 4.4% ± 1.4 | 4.2% ± 1.4 | 7.8% ± 2.5 |
| 95% busy | 13.3% ± 6.8 | 16.8% ± 6.5 | 6.1% ± 2.1 | 5.5% ± 2.7 | 9.9% ± 4.1 |

## Real mix, with the prefix cache

With the cache (`--prefix-cache`), the server rereads only the new part of a conversation.
Here it never forgets, which is better than a real server. The proposal does not mention it.
SSJF ranks steps only by how much they write, so it misses the rereading. That is why our
lead over it is smaller with the cache.

![Percent less time than SSJF with and without the cache](figures/cache-effect.png)

| Load | FCFS | Agentix-style | SSJF, true lengths | SSJF, made-up errors | Once | Once + countdown | **Ours** | Ours + text | Perfect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 4,969.7 | 4,711.5 | 3,953.0 | 4,277.1 | 4,296.6 | 4,304.1 | 3,520.3 | 3,332.7 | 2,588.7 |
| 80% busy | 213.2 | 201.5 | 198.3 | 202.3 | 203.9 | 208.3 | 196.8 | 196.4 | 192.2 |
| 90% busy | 271.4 | 236.0 | 226.3 | 236.9 | 240.7 | 248.1 | 224.2 | 223.4 | 211.1 |
| 95% busy | 323.9 | 263.8 | 248.5 | 262.5 | 275.4 | 284.8 | 242.3 | 243.2 | 224.5 |

| Load | Guess once | Once + countdown | Agentix-style | SSJF, true lengths | SSJF, made-up errors |
| --- | --- | --- | --- | --- | --- |
| All at once | 18.1% ± 1.6 | 18.2% ± 1.6 | 25.3% ± 0.5 | 10.9% ± 1.0 | 17.7% ± 0.9 |
| 80% busy | 3.5% ± 1.4 | 5.5% ± 1.9 | 2.3% ± 0.9 | 0.7% ± 0.7 | 2.7% ± 1.2 |
| 90% busy | 6.8% ± 2.0 | 9.6% ± 3.0 | 5.0% ± 1.6 | 0.9% ± 0.6 | 5.4% ± 1.7 |
| 95% busy | 12.0% ± 5.6 | 14.9% ± 5.3 | 8.2% ± 3.0 | 2.5% ± 1.8 | 7.7% ± 3.6 |

## The mix of tasks

Early guesses easily spot search tasks, so a single guess looked better in our sample.

![Gain over each rival for our sample and the real mix](figures/mix-effect.png)

## One kind of task at a time (95% busy, no cache)

![Gain over each rival for each kind of task alone](figures/by-type.png)

| Type | Cutoff | Guess once | Once + countdown | Agentix-style | SSJF, true lengths | Ranking score, once → ours |
| --- | --- | --- | --- | --- | --- | --- |
| Tool calling | 32 s | 17.9% ± 6.4 | 21.3% ± 5.8 | 5.4% ± 3.2 | 2.5% ± 2.0 | 0.05 → 0.41 |
| Customer service | 256 s | 4.6% ± 1.9 | 0.5% ± 1.5 (tie) | 12.4% ± 5.4 | -9.9% ± 5.8 | 0.02 → 0.27 |
| Search | 0.5 s | 7.6% ± 2.7 | 0.2% ± 0.5 (tie) | 20.2% ± 7.2 | -1.7% ± 2.5 (tie) | 0.09 → 0.26 |

- **For customer service and search, the best Agentix cutoff was the largest or smallest we
  tried,** so Agentix-style acts much like FCFS there.
- **An early guess barely ranks tasks of one kind** (scores near 0, which is random).
- **Countdown ties ours** for customer service and search. Plain guess once does not.
- **SSJF (true lengths) beats ours for customer service.** For search, it is a tie.

## Kinds of tasks the predictor never saw

We trained the trees without some tasks, then tested only on those tasks: (1) about 20% of
customer-service topics, and (2) all search tasks.

![Scores and gains on unseen tasks](figures/unseen.png)

| Task kind | Test tasks | Trained on it: miss / rank | Never saw it: miss / rank |
| --- | --- | --- | --- |
| New customer-service topics | 220 | 51 s / 0.32 | 51 s / 0.32 |
| Search | 618 | 301 s / 0.26 | 352 s / -0.11 |

**New customer-service topics:** 110 tasks per trial. The trees do as well as if they had
trained on them.

| Load | FCFS | Guess once | Once + countdown | Agentix-style | SSJF, true lengths | Ours, trained on it |
| --- | --- | --- | --- | --- | --- | --- |
| All at once | 19.7% ± 1.2 | 5.6% ± 1.6 | 5.1% ± 1.7 | 19.6% ± 1.2 | 2.5% ± 1.5 | 2.8% ± 0.6 |
| 80% busy | 3.0% ± 2.0 | 1.5% ± 1.4 | 1.9% ± 1.6 | 2.8% ± 1.8 | 0.4% ± 0.8 (tie) | 0.5% ± 0.5 (tie) |
| 95% busy | 7.7% ± 3.1 | 3.8% ± 2.3 | 2.7% ± 1.9 | 6.7% ± 2.7 | -0.5% ± 2.1 (tie) | 1.9% ± 1.2 |

**Search:** 200 tasks per trial. The trees rank worse than random. At 80% and 95% busy, ours
loses to everything here, even FCFS. All at once, it beats FCFS and Agentix-style, but loses
to SSJF and to the trees that trained on search.

| Load | FCFS | Guess once | Once + countdown | Agentix-style | SSJF, true lengths | Ours, trained on it |
| --- | --- | --- | --- | --- | --- | --- |
| All at once | 11.1% ± 0.6 | 1.4% ± 0.9 | -22.5% ± 1.2 | 11.1% ± 0.6 | -21.9% ± 1.3 | -27.6% ± 1.2 |
| 80% busy | -1.8% ± 1.1 | -3.1% ± 1.5 | -4.5% ± 1.8 | -1.5% ± 1.1 | -3.8% ± 1.6 | -4.7% ± 1.8 |
| 95% busy | -8.9% ± 3.6 | -15.1% ± 5.9 | -22.6% ± 8.0 | -7.1% ± 3.1 | -24.2% ± 9.3 | -24.7% ± 8.5 |

The proposal's fallback (use work already done when there is little history) is not built yet.

## Tool delays (real mix, 95% busy, no cache)

Our tool delays are guesses, so we tried others. Less time with ours:

![Gain over rivals for several tool delays](figures/tool-delay.png)

| Typical tool delay | Guess once | Once + countdown | Agentix-style | SSJF, true lengths |
| --- | --- | --- | --- | --- |
| 0.1 s | 14.1% ± 7.0 | 17.2% ± 7.0 | 7.1% ± 2.5 | 6.8% ± 3.1 |
| 1 s | 13.3% ± 6.8 | 16.8% ± 6.5 | 6.1% ± 2.1 | 5.5% ± 2.7 |
| 5 s | 12.4% ± 6.3 | 15.6% ± 5.8 | 5.5% ± 1.9 | 4.6% ± 3.1 |
| 20 s | 10.0% ± 4.7 | 13.5% ± 5.0 | 3.6% ± 1.6 | 2.7% ± 2.0 |
| 60 s | 8.0% ± 3.2 | 11.2% ± 3.2 | 2.2% ± 1.0 | 1.5% ± 1.5 (tie) |
| 1 s, every delay the same | 13.7% ± 6.8 | 16.4% ± 6.2 | 6.4% ± 2.4 | 5.6% ± 2.9 |
| 1 s, very uneven delays | 12.8% ± 6.4 | 16.2% ± 6.2 | 5.7% ± 2.1 | 5.1% ± 2.9 |

When tools are slow, tasks spend more time outside the server, so the order matters less.
At 60 s, the lead over SSJF is too close to call.

## Do steps done tell us how many are left?

![Average steps left by steps done for each data type](figures/steps-left.png)

| Type | Correlation, steps done vs steps left | Meaning |
| --- | --- | --- |
| Tool calling | -0.06 | Steps done say almost nothing |
| Customer service | -0.37 | More done usually means fewer left |
| Search | -0.64 | More done means fewer left |

Agentix ranks by work already done, which works best when the tasks that have done more work
also have more left. No type shows that pattern: the link is near 0 for tool calling and
negative for the other two. All moments before each step count, so long tasks count more.

## The slowest tasks (real mix)

95% of tasks finish at least this fast (p95). No cache:

| Load | FCFS | Agentix-style | SSJF, true lengths | SSJF, made-up errors | Once | Once + countdown | **Ours** | Ours + text | Perfect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 11,135.2 | 10,630.3 | 10,375.2 | 10,801.4 | 10,878.9 | 10,885.0 | 9,923.4 | 10,038.3 | 8,981.1 |
| 80% busy | 847.2 | 853.4 | 843.5 | 854.7 | 869.5 | 877.1 | 821.1 | 831.1 | 821.4 |
| 90% busy | 1,026.5 | 965.5 | 955.4 | 988.9 | 1,009.2 | 1,006.2 | 907.1 | 913.8 | 870.8 |
| 95% busy | 1,131.8 | 1,124.1 | 1,109.3 | 1,124.5 | 1,264.5 | 1,244.3 | 1,025.5 | 1,005.0 | 918.2 |

With the cache:

| Load | FCFS | Agentix-style | SSJF, true lengths | SSJF, made-up errors | Once | Once + countdown | **Ours** | Ours + text | Perfect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 9,460.3 | 9,035.2 | 8,505.3 | 8,988.1 | 9,161.5 | 9,163.2 | 8,541.2 | 8,508.0 | 7,653.0 |
| 80% busy | 665.3 | 668.2 | 631.8 | 667.0 | 682.5 | 692.0 | 656.4 | 655.1 | 625.5 |
| 90% busy | 806.5 | 797.7 | 734.1 | 772.4 | 824.9 | 835.4 | 740.6 | 742.0 | 697.6 |
| 95% busy | 935.9 | 941.1 | 864.4 | 894.3 | 1,028.1 | 1,007.6 | 802.0 | 839.0 | 743.3 |

p95 slowdown without the cache (a task's time divided by its time if it ran alone):

| Load | FCFS | Agentix-style | SSJF, true lengths | SSJF, made-up errors | Once | Once + countdown | **Ours** | Ours + text | Perfect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 103.7 | 78.1 | 71.4 | 118.5 | 152.8 | 156.1 | 77.8 | 67.2 | 20.6 |
| 80% busy | 3.1 | 1.7 | 1.8 | 2.0 | 2.3 | 3.1 | 1.7 | 1.7 | 1.5 |
| 90% busy | 5.2 | 2.1 | 2.3 | 2.9 | 3.4 | 4.6 | 2.0 | 2.0 | 1.7 |
| 95% busy | 6.2 | 2.4 | 2.6 | 3.4 | 4.6 | 6.0 | 2.2 | 2.2 | 1.7 |

## Prediction scores (test tasks, time left, no cache)

"Miss" is the average error in seconds, averaged within each task first. "Rank" is Kendall's
tau-b (1 = perfect order, 0 = random). A dash means every guess in the group is the same.
These scores follow our sample's mix.

![Ranking score of the trees by step and data type](figures/prediction-scores.png)

| Group | Examples | Average by step: miss / rank | Trees: miss / rank | Trees + text: miss / rank |
| --- | --- | --- | --- | --- |
| Step 1 | 2,769 | 254 s / - | 164 s / 0.42 | 154 s / 0.51 |
| Step 2 | 2,670 | 247 s / - | 154 s / 0.55 | 148 s / 0.59 |
| Step 3 | 2,215 | 267 s / - | 171 s / 0.54 | 163 s / 0.58 |
| Step 4 | 1,901 | 280 s / - | 182 s / 0.55 | 174 s / 0.58 |
| Step 5 | 1,584 | 292 s / - | 193 s / 0.54 | 185 s / 0.57 |
| Steps 6-10 | 4,596 | 255 s / 0.08 | 183 s / 0.51 | 178 s / 0.53 |
| Steps 11+ | 1,904 | 193 s / 0.10 | 173 s / 0.31 | 166 s / 0.28 |

| Group | Examples | Average by step: miss / rank | Trees: miss / rank | Trees + text: miss / rank |
| --- | --- | --- | --- | --- |
| Tool calling | 4,340 | 141 s / 0.16 | 104 s / 0.39 | 99 s / 0.43 |
| Customer service | 6,113 | 108 s / -0.07 | 49 s / 0.30 | 46 s / 0.37 |
| Search | 7,186 | 383 s / -0.22 | 301 s / 0.26 | 284 s / 0.30 |

**Among tasks waiting in line (real mix).** Each scheduler ranks the same waiting lines, taken
from an FCFS run, at every 20th choice. A scheduler that sees no difference scores 0.

![How well each scheduler ranks waiting tasks](figures/ranking.png)

| Load | Agentix-style | SSJF, true lengths | Once | Once + countdown | Average by step | Ours | Ours + text |
| --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 0.13 | 0.10 | 0.12 | 0.03 | 0.01 | 0.40 | 0.45 |
| 80% busy | 0.16 | 0.12 | 0.11 | -0.02 | 0.09 | 0.41 | 0.43 |
| 90% busy | 0.14 | 0.10 | 0.13 | -0.02 | 0.10 | 0.40 | 0.45 |
| 95% busy | 0.14 | 0.12 | 0.11 | -0.03 | 0.08 | 0.40 | 0.44 |

## Agentix cutoffs

Agentix-style ranks tasks by time already used, in levels. The first cutoff is the time at
which a task drops one level; each later cutoff doubles (8 levels). We tried ten first cutoffs
on **validation** tasks and used the best on **test** tasks. Each cell is Agentix-style's time
as a share of FCFS, averaged over the loads (lower is better; the best is bold):

![Agentix-style time by first cutoff](figures/cutoffs.png)

| First cutoff | Real mix, no cache | Real mix, cache | Our sample, no cache | Our sample, cache | Guessed speeds |
| --- | --- | --- | --- | --- | --- |
| 0.5 s | 96.8% | 97.8% | 96.6% | 98.7% | 95.1% |
| 1 s | 94.3% | 95.6% | 94.1% | 97.0% | 93.8% |
| 2 s | 91.6% | 93.1% | 91.7% | 95.5% | 92.6% |
| 4 s | 90.0% | 91.9% | **90.5%** | 94.3% | 92.5% |
| 8 s | 89.5% | 91.6% | 90.5% | 92.4% | **92.4%** |
| 16 s | 89.3% | 91.6% | 90.9% | **92.4%** | 92.6% |
| 32 s | **89.2%** | **91.6%** | 90.9% | 92.5% | 92.9% |
| 64 s | 89.3% | 91.6% | 90.9% | 92.5% | 93.8% |
| 128 s | 89.7% | 91.8% | 91.4% | 92.9% | 95.6% |
| 256 s | 90.4% | 92.9% | 92.2% | 94.2% | 98.6% |

Only the first cutoff is tuned. The default is still 2 s (`--plas-base-s`).

## Our sample's mix (20% search)

No cache:

| Load | FCFS | Agentix-style | SSJF, true lengths | SSJF, made-up errors | Once | Once + countdown | **Ours** | Ours + text | Perfect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 9,203.9 | 8,323.0 | 7,527.7 | 8,377.1 | 6,055.6 | 6,000.0 | 5,515.3 | 5,336.6 | 4,418.7 |
| 80% busy | 421.9 | 404.8 | 404.2 | 413.9 | 396.4 | 391.9 | 391.4 | 390.3 | 383.7 |
| 90% busy | 524.6 | 476.1 | 463.0 | 483.2 | 441.0 | 435.7 | 433.6 | 428.8 | 412.4 |
| 95% busy | 695.3 | 598.4 | 562.1 | 604.3 | 527.2 | 515.1 | 504.7 | 500.5 | 466.8 |

| Load | Guess once | Once + countdown | Agentix-style | SSJF, true lengths | SSJF, made-up errors |
| --- | --- | --- | --- | --- | --- |
| All at once | 8.9% ± 1.1 | 8.1% ± 1.2 | 33.7% ± 0.9 | 26.7% ± 1.2 | 34.2% ± 1.2 |
| 80% busy | 1.3% ± 0.9 | 0.1% ± 0.3 (tie) | 3.3% ± 1.4 | 3.2% ± 1.1 | 5.4% ± 2.0 |
| 90% busy | 1.7% ± 0.8 | 0.5% ± 0.4 | 8.9% ± 4.2 | 6.3% ± 1.6 | 10.3% ± 3.1 |
| 95% busy | 4.3% ± 2.1 | 2.0% ± 1.3 | 15.7% ± 5.3 | 10.2% ± 2.3 | 16.5% ± 3.9 |

With the cache:

| Load | FCFS | Agentix-style | SSJF, true lengths | SSJF, made-up errors | Once | Once + countdown | **Ours** | Ours + text | Perfect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 6,930.2 | 6,340.5 | 4,713.7 | 5,349.2 | 4,362.5 | 4,338.0 | 4,062.8 | 3,920.2 | 3,239.6 |
| 80% busy | 250.9 | 247.3 | 238.3 | 242.3 | 239.0 | 236.9 | 236.0 | 235.7 | 231.9 |
| 90% busy | 337.9 | 303.8 | 270.7 | 285.4 | 280.8 | 275.6 | 267.5 | 268.3 | 252.8 |
| 95% busy | 444.7 | 400.0 | 321.7 | 349.2 | 345.5 | 327.5 | 315.7 | 315.5 | 290.3 |

| Load | Guess once | Once + countdown | Agentix-style | SSJF, true lengths | SSJF, made-up errors |
| --- | --- | --- | --- | --- | --- |
| All at once | 6.9% ± 1.1 | 6.3% ± 1.2 | 35.9% ± 0.6 | 13.8% ± 0.8 | 24.0% ± 0.8 |
| 80% busy | 1.3% ± 0.7 | 0.4% ± 0.4 | 4.6% ± 1.4 | 1.0% ± 0.4 | 2.6% ± 0.9 |
| 90% busy | 4.7% ± 2.4 | 2.9% ± 2.4 | 11.9% ± 5.3 | 1.2% ± 2.0 (tie) | 6.2% ± 2.5 |
| 95% busy | 8.6% ± 3.0 | 3.6% ± 1.8 | 21.1% ± 6.8 | 1.9% ± 1.6 | 9.6% ± 3.0 |

## Guessed speeds (older setting, our sample's mix)

5,000 tokens/s reading and 50 tokens/s writing:

| Load | FCFS | Agentix-style | SSJF, true lengths | SSJF, made-up errors | Once | Once + countdown | **Ours** | Ours + text | Perfect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 1,985.7 | 1,831.1 | 1,387.3 | 1,574.0 | 1,288.3 | 1,282.6 | 1,203.1 | 1,159.2 | 952.3 |
| 80% busy | 80.6 | 79.3 | 77.2 | 78.4 | 77.5 | 77.0 | 76.7 | 76.6 | 75.4 |
| 90% busy | 104.3 | 94.0 | 86.7 | 90.7 | 89.2 | 88.1 | 86.9 | 86.1 | 81.7 |
| 95% busy | 136.5 | 121.9 | 103.3 | 111.4 | 108.8 | 105.3 | 101.5 | 101.2 | 93.6 |

| Load | Guess once | Once + countdown | Agentix-style | SSJF, true lengths | SSJF, made-up errors |
| --- | --- | --- | --- | --- | --- |
| All at once | 6.6% ± 1.1 | 6.2% ± 1.2 | 34.3% ± 0.7 | 13.3% ± 0.8 | 23.6% ± 0.8 |
| 80% busy | 1.0% ± 0.5 | 0.3% ± 0.3 | 3.3% ± 1.2 | 0.7% ± 0.4 | 2.2% ± 0.9 |
| 90% busy | 2.6% ± 1.2 | 1.4% ± 1.0 | 7.6% ± 2.9 | -0.2% ± 3.0 (tie) | 4.3% ± 1.6 |
| 95% busy | 6.7% ± 2.7 | 3.6% ± 1.6 | 16.7% ± 5.9 | 1.8% ± 1.2 | 8.9% ± 2.7 |

## Limits

- The speeds come from an old GPU, a small model (1.5B), and no serving software.
- The same speeds are used at every load, even when fewer than 8 requests run.
- Tool delays are guesses.
- The trees learn from our sample's mix, not the real mix.
- The real mix has only 3 search tasks per trial.
- Trials reuse the same test tasks, so the ranges may be too narrow.
- Each predictor was trained once, so small differences between two trained models may be luck.

## Reproduce

```bash
python3 -m venv venv && source venv/bin/activate
python -m pip install -r requirements.txt      # on a Mac: brew install libomp first

# About 1 GB. Search has only 5,968 rows.
mkdir -p data/raw/slice-30k
for f in search interactive_agent tool_calling; do
  curl -sL "https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2/resolve/main/data/$f.jsonl" \
    | head -n 12000 > data/raw/slice-30k/$f.jsonl
done
python scripts/prepare_data.py data/raw/slice-30k data/processed/slice-30k-v2

# Train, tune the cutoffs, and test every setting (about 15 minutes).
python scripts/run_experiments.py data/processed/slice-30k-v2 results-new
python -m pip install matplotlib
python scripts/make_figures.py results-new figures-new
```

Reruns differ a little, because prediction time is measured again on each run.
