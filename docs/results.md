# Results (Dec 2, 2026)

All times are **simulated seconds**. No agent model ran.

## Main points

Numbers are for the **real data mix** at measured speeds, without the prefix cache.

- **Guessing every step beats guessing once:** 25.0% less time all at
  once and 13.3% less at 95% busy. Against guessing once and counting down, it
  is 25.1% and 16.8%.
- **Against countdown, almost all of the gain comes from tool-calling tasks** (71% of the
  real mix). For customer service and search alone, the gain is 0.5% or less.
- **Ours beats Agentix-style:** 6.1% less time at 95% busy.
- **Ours beats SSJF with true lengths on average:** 5.5% less at 95% busy,
  and 2.5% with the cache. But SSJF wins when all tasks are customer service.
- **The mix matters.** Our sample has far too many search tasks, which made a single guess
  look better than it is: at 95% busy, the gain over countdown was only 2.0%.

## Setup

- **Data:** the first 12,000 rows of each file (29,968 conversations, because search
  has only 5,968). A spot check found the first rows similar to the rest.
- **Real mix:** each trial has 356 tool-calling, 141 customer-service, and 3 search test
  tasks, matching the full dataset's shares (71.3%, 28.1%, 0.6%).
- **Tasks:** 20 trials of 500 test tasks, drawn from 2,769.
- **Server:** 8 slots. No scheduler interrupts a running step.
- **Speeds:** 275 tokens/s reading and 15 tokens/s writing, measured with 8 requests
  at once (see the README). Trees are retrained for each speed setting.
- **Tool delays:** still guesses (median 1 s).
- **Prediction time:** counted, about 0.04 ms for the trees.
- **SSJF is a stand-in.** One version knows the true reply lengths. The other adds made-up
  errors. A trained SSJF and BERT are skipped for now.
- **Trees + text is an extra.** The proposal does not list it.

## Real mix, no cache (main result)

Average time to finish a task:

| Load | FCFS | Agentix-style | SSJF, true lengths | SSJF, made-up errors | Trees, once | Trees, once + countdown | **Trees, every step (ours)** | Trees + text, every step | Perfect guesses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 5,559.7 | 5,200.2 | 4,871.3 | 5,138.0 | 5,331.6 | 5,338.0 | 3,996.6 | 3,798.0 | 2,941.2 |
| 80% busy | 255.7 | 239.2 | 239.3 | 243.9 | 245.3 | 251.7 | 234.7 | 234.7 | 230.1 |
| 90% busy | 325.0 | 276.4 | 275.9 | 286.6 | 286.5 | 296.3 | 264.3 | 263.7 | 250.8 |
| 95% busy | 377.9 | 302.8 | 300.8 | 315.2 | 327.9 | 341.4 | 284.2 | 282.0 | 263.6 |

Ours against each rival, on the same trials (negative is faster; ranges are 95%):

| Load | Agentix-style | Guess once | Guess once + countdown | SSJF, true lengths | SSJF, made-up errors |
| --- | --- | --- | --- | --- | --- |
| All at once | -1,203.6 ± 20.7 s (-23.1%) | -1,335.0 ± 108.6 s (-25.0%) | -1,341.3 ± 109.8 s (-25.1%) | -874.7 ± 71.4 s (-18.0%) | -1,141.4 ± 63.5 s (-22.2%) |
| 80% busy | -4.5 ± 1.4 s (-1.9%) | -10.5 ± 4.6 s (-4.3%) | -17.0 ± 6.6 s (-6.7%) | -4.5 ± 2.3 s (-1.9%) | -9.2 ± 3.9 s (-3.8%) |
| 90% busy | -12.2 ± 4.0 s (-4.4%) | -22.2 ± 6.5 s (-7.8%) | -32.0 ± 8.7 s (-10.8%) | -11.7 ± 3.8 s (-4.2%) | -22.3 ± 7.0 s (-7.8%) |
| 95% busy | -18.6 ± 6.4 s (-6.1%) | -43.7 ± 22.2 s (-13.3%) | -57.2 ± 22.3 s (-16.8%) | -16.6 ± 8.1 s (-5.5%) | -31.1 ± 12.9 s (-9.9%) |

## Real mix, with the prefix cache

With the cache (`--prefix-cache`), the server rereads only the new part of a conversation.
Here it never forgets, which is better than a real server. The proposal does not mention it.
It is here because it changes the SSJF result.

| Load | FCFS | Agentix-style | SSJF, true lengths | SSJF, made-up errors | Trees, once | Trees, once + countdown | **Trees, every step (ours)** | Trees + text, every step | Perfect guesses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 4,969.7 | 4,711.5 | 3,953.0 | 4,277.1 | 4,296.6 | 4,304.1 | 3,520.3 | 3,332.7 | 2,588.7 |
| 80% busy | 213.2 | 201.5 | 198.3 | 202.3 | 203.9 | 208.3 | 196.8 | 196.4 | 192.2 |
| 90% busy | 271.4 | 236.0 | 226.3 | 236.9 | 240.7 | 248.1 | 224.2 | 223.4 | 211.1 |
| 95% busy | 323.9 | 263.8 | 248.5 | 262.5 | 275.4 | 284.8 | 242.3 | 243.2 | 224.5 |

| Load | Agentix-style | Guess once | Guess once + countdown | SSJF, true lengths | SSJF, made-up errors |
| --- | --- | --- | --- | --- | --- |
| All at once | -1,191.2 ± 23.2 s (-25.3%) | -776.2 ± 68.9 s (-18.1%) | -783.8 ± 69.7 s (-18.2%) | -432.7 ± 38.5 s (-10.9%) | -756.7 ± 40.0 s (-17.7%) |
| 80% busy | -4.7 ± 1.9 s (-2.3%) | -7.0 ± 2.9 s (-3.5%) | -11.5 ± 4.0 s (-5.5%) | -1.5 ± 1.3 s (-0.7%) | -5.5 ± 2.4 s (-2.7%) |
| 90% busy | -11.8 ± 3.9 s (-5.0%) | -16.4 ± 4.9 s (-6.8%) | -23.9 ± 7.5 s (-9.6%) | -2.0 ± 1.3 s (-0.9%) | -12.7 ± 4.1 s (-5.4%) |
| 95% busy | -21.6 ± 7.8 s (-8.2%) | -33.1 ± 15.5 s (-12.0%) | -42.5 ± 15.1 s (-14.9%) | -6.3 ± 4.6 s (-2.5%) | -20.3 ± 9.4 s (-7.7%) |

SSJF ranks steps only by how much they write, so it misses the rereading. That is why our
lead over it is smaller with the cache.

## One type at a time (95% busy, no cache)

Average time when all tasks are one type. The Agentix cutoff (32 s) was tuned for the mix,
not for each type.

| Type | FCFS | Agentix-style | SSJF, true lengths | Once | Once + countdown | Ours | Perfect | Ours vs once + countdown | Ours vs SSJF | Ranking score, once → ours |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tool calling | 462 | 357 | 346 | 411 | 429 | 337 | 302 | -21.3% | -2.5% | 0.05 → 0.41 |
| Customer service | 292 | 309 | 236 | 272 | 261 | 259 | 199 | -0.5% (tie) | +9.9% | 0.02 → 0.27 |
| Search | 2,049 | 2,563 | 1,648 | 1,814 | 1,680 | 1,676 | 1,421 | -0.2% (tie) | +1.7% (tie) | 0.09 → 0.26 |

- **The early guess barely ranks tasks of one type** (scores of 0.02 to 0.10, where 0 is
  random). In our sample, it mostly told search tasks from the rest.
- **Countdown ties ours for customer service and search.** Plain guess once does not. At 80%
  busy, search has a tiny gain over countdown (0.2%).
- **SSJF (true lengths) beats ours for customer service:** ours takes 9.9% longer at 95% busy
  and 1.2% longer at 80%. For search at 95% busy, it is a tie.

## The slowest tasks (real mix)

95% of tasks finish at least this fast (p95), without the cache:

| Load | FCFS | Agentix-style | SSJF, true lengths | SSJF, made-up errors | Trees, once | Trees, once + countdown | **Trees, every step (ours)** | Trees + text, every step | Perfect guesses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 11,135.2 | 10,630.3 | 10,375.2 | 10,801.4 | 10,878.9 | 10,885.0 | 9,923.4 | 10,038.3 | 8,981.1 |
| 80% busy | 847.2 | 853.4 | 843.5 | 854.7 | 869.5 | 877.1 | 821.1 | 831.1 | 821.4 |
| 90% busy | 1,026.5 | 965.5 | 955.4 | 988.9 | 1,009.2 | 1,006.2 | 907.1 | 913.8 | 870.8 |
| 95% busy | 1,131.8 | 1,124.1 | 1,109.3 | 1,124.5 | 1,264.5 | 1,244.3 | 1,025.5 | 1,005.0 | 918.2 |

With the cache:

| Load | FCFS | Agentix-style | SSJF, true lengths | SSJF, made-up errors | Trees, once | Trees, once + countdown | **Trees, every step (ours)** | Trees + text, every step | Perfect guesses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 9,460.3 | 9,035.2 | 8,505.3 | 8,988.1 | 9,161.5 | 9,163.2 | 8,541.2 | 8,508.0 | 7,653.0 |
| 80% busy | 665.3 | 668.2 | 631.8 | 667.0 | 682.5 | 692.0 | 656.4 | 655.1 | 625.5 |
| 90% busy | 806.5 | 797.7 | 734.1 | 772.4 | 824.9 | 835.4 | 740.6 | 742.0 | 697.6 |
| 95% busy | 935.9 | 941.1 | 864.4 | 894.3 | 1,028.1 | 1,007.6 | 802.0 | 839.0 | 743.3 |

p95 slowdown without the cache (a task's time divided by its time if it ran alone):

| Load | FCFS | Agentix-style | SSJF, true lengths | SSJF, made-up errors | Trees, once | Trees, once + countdown | **Trees, every step (ours)** | Trees + text, every step | Perfect guesses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 103.7 | 78.1 | 71.4 | 118.5 | 152.8 | 156.1 | 77.8 | 67.2 | 20.6 |
| 80% busy | 3.1 | 1.7 | 1.8 | 2.0 | 2.3 | 3.1 | 1.7 | 1.7 | 1.5 |
| 90% busy | 5.2 | 2.1 | 2.3 | 2.9 | 3.4 | 4.6 | 2.0 | 2.0 | 1.7 |
| 95% busy | 6.2 | 2.4 | 2.6 | 3.4 | 4.6 | 6.0 | 2.2 | 2.2 | 1.7 |

## Prediction scores (test tasks, time left, no cache)

"Miss" is the average error in seconds, averaged within each task first. "Rank" is Kendall's
tau-b (1 = perfect order, 0 = random). A dash means every guess in the group is the same.
These scores use all test examples, so they follow our sample's mix.

**By step:**

| Group | Examples | Average by step: miss / rank | Trees: miss / rank | Trees + text: miss / rank |
| --- | --- | --- | --- | --- |
| Step 1 | 2,769 | 254 s / - | 164 s / 0.42 | 154 s / 0.51 |
| Step 2 | 2,670 | 247 s / - | 154 s / 0.55 | 148 s / 0.59 |
| Step 3 | 2,215 | 267 s / - | 171 s / 0.54 | 163 s / 0.58 |
| Step 4 | 1,901 | 280 s / - | 182 s / 0.55 | 174 s / 0.58 |
| Step 5 | 1,584 | 292 s / - | 193 s / 0.54 | 185 s / 0.57 |
| Steps 6-10 | 4,596 | 255 s / 0.08 | 183 s / 0.51 | 178 s / 0.53 |
| Steps 11+ | 1,904 | 193 s / 0.10 | 173 s / 0.31 | 166 s / 0.28 |

**By data type:**

| Group | Examples | Average by step: miss / rank | Trees: miss / rank | Trees + text: miss / rank |
| --- | --- | --- | --- | --- |
| Tool calling | 4,340 | 141 s / 0.16 | 104 s / 0.39 | 99 s / 0.43 |
| Customer service | 6,113 | 108 s / -0.07 | 49 s / 0.30 | 46 s / 0.37 |
| Search | 7,186 | 383 s / -0.22 | 301 s / 0.26 | 284 s / 0.30 |

**Among tasks waiting in line (real mix).** Each scheduler ranks the same waiting lines,
taken from an FCFS run, at every 20th choice. A scheduler that sees no difference scores 0.

| Load | Agentix-style | SSJF, true lengths | Trees, once | Trees, once + countdown | Average by step, every step | Trees, every step (ours) | Trees + text, every step |
| --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 0.13 | 0.10 | 0.12 | 0.03 | 0.01 | 0.40 | 0.45 |
| 80% busy | 0.16 | 0.12 | 0.11 | -0.02 | 0.09 | 0.41 | 0.43 |
| 90% busy | 0.14 | 0.10 | 0.13 | -0.02 | 0.10 | 0.40 | 0.45 |
| 95% busy | 0.14 | 0.12 | 0.11 | -0.03 | 0.08 | 0.40 | 0.44 |

## Agentix cutoffs

Agentix-style ranks tasks by time already used, in levels. The first cutoff is the
time at which a task drops one level; each later cutoff doubles (8 levels). We tried ten
first cutoffs on the **validation** tasks and used the best one on the **test** tasks. The
table shows Agentix-style's average time as a share of FCFS, averaged over the four loads
(lower is better; the best is bold):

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

We tuned only the first cutoff, for average time, with one value for all four loads. The
doubling and the 8 levels stayed the same. The default is still 2 s (`--plas-base-s`).

## Our sample's mix (20% search)

The same runs without `--mix`, with cutoffs of 4 s (no cache) and 16 s (cache).

**No cache:**

| Load | FCFS | Agentix-style | SSJF, true lengths | SSJF, made-up errors | Trees, once | Trees, once + countdown | **Trees, every step (ours)** | Trees + text, every step | Perfect guesses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 9,203.9 | 8,323.0 | 7,527.7 | 8,377.1 | 6,055.6 | 6,000.0 | 5,515.3 | 5,336.6 | 4,418.7 |
| 80% busy | 421.9 | 404.8 | 404.2 | 413.9 | 396.4 | 391.9 | 391.4 | 390.3 | 383.7 |
| 90% busy | 524.6 | 476.1 | 463.0 | 483.2 | 441.0 | 435.7 | 433.7 | 428.8 | 412.4 |
| 95% busy | 695.3 | 598.4 | 562.1 | 604.3 | 527.2 | 515.1 | 504.7 | 500.5 | 466.8 |

| Load | Agentix-style | Guess once | Guess once + countdown | SSJF, true lengths | SSJF, made-up errors |
| --- | --- | --- | --- | --- | --- |
| All at once | -2,807.7 ± 73.2 s (-33.7%) | -540.2 ± 69.6 s (-8.9%) | -484.7 ± 72.4 s (-8.1%) | -2,012.4 ± 94.0 s (-26.7%) | -2,861.7 ± 97.8 s (-34.2%) |
| 80% busy | -13.5 ± 5.5 s (-3.3%) | -5.0 ± 3.4 s (-1.3%) | -0.5 ± 1.2 s (-0.1%) (tie) | -12.9 ± 4.5 s (-3.2%) | -22.5 ± 8.4 s (-5.4%) |
| 90% busy | -42.5 ± 20.0 s (-8.9%) | -7.4 ± 3.5 s (-1.7%) | -2.0 ± 1.9 s (-0.5%) | -29.3 ± 7.5 s (-6.3%) | -49.5 ± 15.1 s (-10.2%) |
| 95% busy | -93.7 ± 31.9 s (-15.7%) | -22.5 ± 11.3 s (-4.3%) | -10.5 ± 6.6 s (-2.0%) | -57.4 ± 12.8 s (-10.2%) | -99.6 ± 23.5 s (-16.5%) |

**With the cache:**

| Load | FCFS | Agentix-style | SSJF, true lengths | SSJF, made-up errors | Trees, once | Trees, once + countdown | **Trees, every step (ours)** | Trees + text, every step | Perfect guesses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 6,930.2 | 6,340.5 | 4,713.7 | 5,349.2 | 4,362.5 | 4,338.0 | 4,062.8 | 3,920.2 | 3,239.6 |
| 80% busy | 250.9 | 247.3 | 238.3 | 242.3 | 239.0 | 236.9 | 236.0 | 235.7 | 231.9 |
| 90% busy | 337.9 | 303.8 | 270.7 | 285.4 | 280.8 | 275.6 | 267.5 | 268.3 | 252.8 |
| 95% busy | 444.7 | 400.0 | 321.7 | 349.2 | 345.5 | 327.5 | 315.7 | 315.5 | 290.3 |

| Load | Agentix-style | Guess once | Guess once + countdown | SSJF, true lengths | SSJF, made-up errors |
| --- | --- | --- | --- | --- | --- |
| All at once | -2,277.8 ± 40.5 s (-35.9%) | -299.7 ± 49.9 s (-6.9%) | -275.2 ± 50.2 s (-6.3%) | -650.9 ± 37.3 s (-13.8%) | -1,286.5 ± 43.3 s (-24.0%) |
| 80% busy | -11.3 ± 3.6 s (-4.6%) | -3.1 ± 1.6 s (-1.3%) | -0.9 ± 0.9 s (-0.4%) | -2.4 ± 1.0 s (-1.0%) | -6.3 ± 2.3 s (-2.6%) |
| 90% busy | -36.2 ± 16.2 s (-11.9%) | -13.3 ± 6.8 s (-4.7%) | -8.0 ± 6.7 s (-2.9%) | -3.1 ± 5.5 s (-1.2%) (tie) | -17.8 ± 7.2 s (-6.2%) |
| 95% busy | -84.3 ± 27.1 s (-21.1%) | -29.8 ± 10.5 s (-8.6%) | -11.8 ± 5.9 s (-3.6%) | -6.0 ± 5.0 s (-1.9%) | -33.5 ± 10.4 s (-9.6%) |

The 5% slowest tasks (p95), no cache:

| Load | FCFS | Agentix-style | SSJF, true lengths | SSJF, made-up errors | Trees, once | Trees, once + countdown | **Trees, every step (ours)** | Trees + text, every step | Perfect guesses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 19,224.2 | 19,105.6 | 17,709.1 | 18,389.2 | 17,377.7 | 17,310.0 | 17,300.0 | 17,034.2 | 15,838.2 |
| 80% busy | 1,529.8 | 1,614.8 | 1,500.6 | 1,535.4 | 1,521.9 | 1,489.3 | 1,503.0 | 1,485.8 | 1,477.5 |
| 90% busy | 1,794.6 | 2,054.5 | 1,673.2 | 1,754.9 | 1,696.9 | 1,698.5 | 1,692.8 | 1,670.5 | 1,593.3 |
| 95% busy | 2,243.8 | 2,764.1 | 2,026.7 | 2,208.6 | 1,968.4 | 1,998.5 | 1,961.1 | 1,928.7 | 1,820.9 |

With the cache:

| Load | FCFS | Agentix-style | SSJF, true lengths | SSJF, made-up errors | Trees, once | Trees, once + countdown | **Trees, every step (ours)** | Trees + text, every step | Perfect guesses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 11,831.6 | 11,428.7 | 10,505.1 | 10,960.1 | 10,866.0 | 10,816.6 | 10,654.1 | 10,581.4 | 9,890.1 |
| 80% busy | 724.6 | 785.5 | 699.3 | 715.9 | 744.5 | 719.4 | 710.6 | 715.8 | 701.0 |
| 90% busy | 1,013.6 | 1,131.0 | 813.5 | 905.2 | 984.0 | 938.1 | 868.2 | 862.0 | 786.2 |
| 95% busy | 1,275.0 | 1,680.4 | 1,048.4 | 1,158.8 | 1,208.8 | 1,123.8 | 1,033.7 | 1,040.2 | 931.4 |

## Guessed speeds (older setting, our sample's mix)

5,000 tokens/s reading and 50 tokens/s writing, with the first cutoff at 8 s:

| Load | FCFS | Agentix-style | SSJF, true lengths | SSJF, made-up errors | Trees, once + countdown | **Trees, every step (ours)** | Trees + text, every step | Perfect guesses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 1,985.7 | 1,831.1 | 1,387.3 | 1,574.0 | 1,282.6 | 1,203.1 | 1,159.2 | 952.3 |
| 80% busy | 80.6 | 79.3 | 77.2 | 78.4 | 77.0 | 76.7 | 76.6 | 75.4 |
| 90% busy | 104.3 | 94.0 | 86.7 | 90.7 | 88.1 | 86.9 | 86.1 | 81.7 |
| 95% busy | 136.5 | 121.9 | 103.3 | 111.4 | 105.3 | 101.5 | 101.1 | 93.6 |

| Load | Agentix-style | Guess once + countdown | SSJF, true lengths |
| --- | --- | --- | --- |
| All at once | -628.0 ± 13.4 s (-34.3%) | -79.5 ± 14.9 s (-6.2%) | -184.2 ± 11.4 s (-13.3%) |
| 80% busy | -2.6 ± 1.0 s (-3.3%) | -0.2 ± 0.2 s (-0.3%) | -0.5 ± 0.3 s (-0.7%) |
| 90% busy | -7.2 ± 2.7 s (-7.6%) | -1.3 ± 0.9 s (-1.4%) | +0.1 ± 2.6 s (+0.2%) (tie) |
| 95% busy | -20.3 ± 7.3 s (-16.7%) | -3.7 ± 1.7 s (-3.6%) | -1.8 ± 1.2 s (-1.8%) |

## Limits

- The speeds come from an old GPU, a small model (1.5B), and no serving software.
- The same speeds are used at every load, even when fewer than 8 requests run.
- Tool delays are guesses.
- The trees learn from our sample's mix, not the real mix.
- The real mix has only 3 search tasks per trial.
- Trials reuse the same 2,769 test tasks, so the ranges may be too narrow.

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

# Main result (real mix, no cache). For the cache, add --prefix-cache to both commands.
# For our sample's mix, drop --mix and use --plas-base-s 4 (no cache) or 16 (cache).
python scripts/train_predictors.py data/processed/slice-30k-v2 data/predictions/measured \
    --prefill-tps 275 --decode-tps 15
python scripts/simulate.py data/processed/slice-30k-v2 --prefill-tps 275 --decode-tps 15 \
    --mix search=5968 interactive_agent=278880 tool_calling=707052 --ready-tau 20 \
    --plas-base-s 32 --split test --trials 20 --loads batch 0.8 0.9 0.95 \
    --policies fcfs plas ssjf ssjf-noisy oracle \
    --predictions mean=data/predictions/measured/step-mean.parquet \
                  gbt=data/predictions/measured/gbt.parquet \
                  text=data/predictions/measured/gbt-text.parquet \
    --versus fcfs plas static:gbt once:gbt ssjf ssjf-noisy --output data/results/real-mix.json

# One type at a time: drop --mix and use --subsets tool_calling (or another type).
# Scores by step and type are in data/predictions/measured/metrics.json.

# Choosing the Agentix cutoff on validation tasks. Average the four loads.
for b in 0.5 1 2 4 8 16 32 64 128 256; do
  python scripts/simulate.py data/processed/slice-30k-v2 --prefill-tps 275 --decode-tps 15 \
      --mix search=5968 interactive_agent=278880 tool_calling=707052 \
      --plas-base-s $b --split validation --trials 20 --loads batch 0.8 0.9 0.95 \
      --policies fcfs plas --output data/results/cutoff-$b.json
done
```

Reruns differ by a few hundredths of a percent, because prediction time is measured again on
each run. Use the same speeds and cache setting in both scripts. Nothing checks that they match.
