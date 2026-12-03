# Results (Dec 2, 2026)

All times are **simulated seconds**. No agent model ran.

## Main points

- **Our scheduler clearly beats FCFS, Agentix-style, and SSJF on average time** at the
  measured speeds without the cache. With the cache, it ties SSJF at 90% busy.
- **Guessing every step beats guessing once,** but mostly when the server is very
  busy. Without the cache, 80% busy is too close to call, and the gain at 90% is
  barely clear (0.5%).
- **It is not always better for the slowest tasks.** See the p95 section.
- **The lead over SSJF depends on the cache:** 10.2% at 95% busy without it, but
  1.9% with it.

## Setup

- **Data:** the first 12,000 rows of each file (29,968 conversations, because search
  has only 5,968). A spot check found the first rows similar to the rest.
- **Tasks:** 20 trials of 500 tasks, drawn from 2,769 test tasks.
- **Server:** 8 slots. No scheduler interrupts a running step.
- **Speeds:** 275 tokens/s reading and 15 tokens/s writing, measured with 8 requests
  at once (see the README). Trees are retrained for each speed setting.
- **Tool delays:** still guesses (median 1 s).
- **Prediction time:** counted, about 0.04 ms for the trees.
- **SSJF:** knows the true reply lengths, so a real one would probably do worse.

## Measured speeds, no cache (main result)

Average time to finish a task:

| Load | FCFS | Agentix-style | SSJF | Trees, once | **Trees, every step (ours)** | Trees + text, every step | Perfect guesses |
| --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 9,203.9 | 8,323.0 | 7,527.7 | 6,000.0 | 5,515.3 | 5,336.7 | 4,418.7 |
| 80% busy | 421.9 | 404.8 | 404.2 | 391.9 | 391.4 | 390.3 | 383.7 |
| 90% busy | 524.6 | 476.1 | 463.0 | 435.7 | 433.7 | 428.7 | 412.4 |
| 95% busy | 695.3 | 598.4 | 562.1 | 515.1 | 504.7 | 500.4 | 466.8 |

Ours against each rival, on the same trials (negative is faster; ranges are 95%):

| Load | Against Agentix-style | Against guessing once | Against SSJF |
| --- | --- | --- | --- |
| All at once | -2,807.7 ± 73.2 s (-33.7%) | -484.7 ± 72.4 s (-8.1%) | -2,012.4 ± 94.0 s (-26.7%) |
| 80% busy | -13.5 ± 5.5 s (-3.3%) | -0.5 ± 1.2 s (-0.1%) | -12.9 ± 4.5 s (-3.2%) |
| 90% busy | -42.5 ± 20.0 s (-8.9%) | -2.0 ± 1.9 s (-0.5%) | -29.3 ± 7.5 s (-6.3%) |
| 95% busy | -93.7 ± 31.9 s (-15.7%) | -10.5 ± 6.6 s (-2.0%) | -57.4 ± 12.8 s (-10.2%) |

## Measured speeds, with the prefix cache

With the cache (`--prefix-cache`), the server rereads only the new part of a
conversation. Here it never forgets, which is better than a real server. The
proposal does not mention it. It is here because it changes the SSJF result.

| Load | FCFS | Agentix-style | SSJF | Trees, once | **Trees, every step (ours)** | Trees + text, every step | Perfect guesses |
| --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 6,930.2 | 6,340.5 | 4,713.7 | 4,338.0 | 4,062.8 | 3,920.2 | 3,239.6 |
| 80% busy | 250.9 | 247.3 | 238.3 | 236.9 | 236.0 | 235.7 | 231.9 |
| 90% busy | 337.9 | 303.8 | 270.7 | 275.6 | 267.5 | 268.5 | 252.8 |
| 95% busy | 444.7 | 400.0 | 321.7 | 327.5 | 315.7 | 315.7 | 290.3 |

| Load | Against Agentix-style | Against guessing once | Against SSJF |
| --- | --- | --- | --- |
| All at once | -2,277.8 ± 40.5 s (-35.9%) | -275.2 ± 50.2 s (-6.3%) | -650.9 ± 37.3 s (-13.8%) |
| 80% busy | -11.3 ± 3.6 s (-4.6%) | -0.9 ± 0.9 s (-0.4%) | -2.4 ± 1.0 s (-1.0%) |
| 90% busy | -36.2 ± 16.2 s (-11.9%) | -8.0 ± 6.7 s (-2.9%) | -3.1 ± 5.5 s (-1.2%) |
| 95% busy | -84.3 ± 27.1 s (-21.1%) | -11.8 ± 5.9 s (-3.6%) | -6.0 ± 5.0 s (-1.9%) |

**Why it matters:** SSJF ranks steps only by how much they write. Without the cache,
rereading takes much of the time, and SSJF ignores that.

## The slowest tasks (p95)

95% of tasks finish at least this fast. Ours (trees, every step) beats Agentix-style at
every load. Against SSJF it is mixed: without the cache it ranges from 3% faster to 1%
slower, and with the cache from 1% faster to 7% slower (90% busy).

Measured, no cache:

| Load | FCFS | Agentix-style | SSJF | Trees, once | **Trees, every step (ours)** | Trees + text, every step | Perfect guesses |
| --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 19,224.2 | 19,105.6 | 17,709.1 | 17,310.0 | 17,300.0 | 17,033.0 | 15,838.2 |
| 80% busy | 1,529.8 | 1,614.8 | 1,500.6 | 1,489.3 | 1,503.0 | 1,486.6 | 1,477.5 |
| 90% busy | 1,794.6 | 2,054.5 | 1,673.2 | 1,698.5 | 1,692.8 | 1,668.9 | 1,593.3 |
| 95% busy | 2,243.8 | 2,764.1 | 2,026.7 | 1,998.5 | 1,961.1 | 1,928.4 | 1,820.9 |

Measured, with the cache:

| Load | FCFS | Agentix-style | SSJF | Trees, once | **Trees, every step (ours)** | Trees + text, every step | Perfect guesses |
| --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 11,831.6 | 11,428.7 | 10,505.1 | 10,816.6 | 10,654.1 | 10,586.7 | 9,890.1 |
| 80% busy | 724.6 | 785.5 | 699.3 | 719.4 | 710.6 | 715.8 | 701.0 |
| 90% busy | 1,013.6 | 1,131.0 | 813.5 | 938.1 | 868.2 | 868.9 | 786.2 |
| 95% busy | 1,275.0 | 1,680.4 | 1,048.4 | 1,123.8 | 1,033.7 | 1,039.9 | 931.4 |

## Agentix cutoffs

Agentix-style ranks tasks by time already used, in levels. The first cutoff is the
time at which a task drops one level; each later cutoff doubles (8 levels). We used 2 s
before, with the last cutoff at 128 s. That was too short for the measured speeds.

We tried ten cutoffs on the **validation** tasks and used the best one on the **test**
tasks. The table shows Agentix-style's average time as a share of FCFS, averaged over the
four loads (lower is better; the best is bold):

| First cutoff | Measured, no cache | Measured, cache | Guessed speeds |
| --- | --- | --- | --- |
| 0.5 s | 96.6% | 98.7% | 95.1% |
| 1 s | 94.1% | 97.0% | 93.8% |
| 2 s | 91.7% | 95.5% | 92.6% |
| 4 s | **90.5%** | 94.3% | 92.5% |
| 8 s | 90.5% | 92.4% | **92.4%** |
| 16 s | 90.9% | **92.4%** | 92.6% |
| 32 s | 90.9% | 92.5% | 92.9% |
| 64 s | 90.9% | 92.5% | 93.8% |
| 128 s | 91.4% | 92.9% | 95.6% |
| 256 s | 92.2% | 94.2% | 98.6% |

This made Agentix-style's **average** faster at every load, so our lead over it got
smaller. At 95% busy without the cache, it fell from 17.5% to 15.7%. Without the cache,
its slowest tasks (p95) got slower at 80%, 90%, and 95% busy.

We tuned only the first cutoff, for average time, with one value for all four loads. The
doubling and the 8 levels stayed the same. No code changed: `--plas-base-s` already
existed, and its default is still 2 s.

## Guessed speeds (older setting)

5,000 tokens/s reading and 50 tokens/s writing, with the first cutoff at 8 s:

| Load | FCFS | Agentix-style | SSJF | Trees, once | **Trees, every step (ours)** | Trees + text, every step | Perfect guesses |
| --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 1,985.7 | 1,831.1 | 1,387.3 | 1,282.6 | 1,203.1 | 1,159.2 | 952.3 |
| 80% busy | 80.6 | 79.3 | 77.2 | 77.0 | 76.7 | 76.6 | 75.4 |
| 90% busy | 104.3 | 94.0 | 86.7 | 88.1 | 86.9 | 86.1 | 81.7 |
| 95% busy | 136.5 | 121.9 | 103.3 | 105.3 | 101.5 | 101.1 | 93.6 |

| Load | Against Agentix-style | Against guessing once | Against SSJF |
| --- | --- | --- | --- |
| All at once | -628.0 ± 13.4 s (-34.3%) | -79.5 ± 14.9 s (-6.2%) | -184.2 ± 11.4 s (-13.3%) |
| 80% busy | -2.6 ± 1.0 s (-3.3%) | -0.2 ± 0.2 s (-0.3%) | -0.5 ± 0.3 s (-0.7%) |
| 90% busy | -7.2 ± 2.7 s (-7.6%) | -1.3 ± 0.9 s (-1.4%) | +0.1 ± 2.6 s (+0.2%) |
| 95% busy | -20.3 ± 7.3 s (-16.7%) | -3.7 ± 1.7 s (-3.6%) | -1.8 ± 1.2 s (-1.8%) |

## Limits

- The speeds come from an old GPU, a small model (1.5B), and no serving software.
- The same speeds are used at every load, even when fewer than 8 requests run.
- Tool delays are guesses.
- The whole sample is 20% search, but the real dataset is about 1% search.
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

# Main result. For the cache: add --prefix-cache to both commands and use --plas-base-s 16.
python scripts/train_predictors.py data/processed/slice-30k-v2 data/predictions/measured \
    --prefill-tps 275 --decode-tps 15
python scripts/simulate.py data/processed/slice-30k-v2 --prefill-tps 275 --decode-tps 15 \
    --plas-base-s 4 --split test --trials 20 --loads batch 0.8 0.9 0.95 \
    --policies fcfs plas ssjf ssjf-noisy oracle \
    --predictions gbt=data/predictions/measured/gbt.parquet \
                  text=data/predictions/measured/gbt-text.parquet \
    --versus fcfs plas static:gbt ssjf --output data/results/measured.json

# Choosing the Agentix cutoff on validation tasks. Average the four loads.
for b in 0.5 1 2 4 8 16 32 64 128 256; do
  python scripts/simulate.py data/processed/slice-30k-v2 --prefill-tps 275 --decode-tps 15 \
      --plas-base-s $b --split validation --trials 20 --loads batch 0.8 0.9 0.95 \
      --policies fcfs plas --output data/results/cutoff-$b.json
done
```

A rerun of the main commands in a fresh copy matched these averages within 0.03%. The
small gap is there because prediction time is measured again on each run.

Use the same speeds and cache setting in both scripts. Nothing checks that they match.
