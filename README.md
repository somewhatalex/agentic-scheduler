# agentic-scheduler

Step-Level Remaining-Work Prediction for Scheduling LLM Agents (CSE 585).

## Quick start

No GPU, model, or Hugging Face token is needed. Python 3.10+.

```bash
python3 -m venv venv && source venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/make_demo_data.py data/raw/demo
python scripts/prepare_data.py data/raw/demo data/processed/demo-v2 --strict
python scripts/inspect_processed.py data/processed/demo-v2
```

Output directories must be new; existing results are never overwritten.
`data/` is gitignored. Do not commit data files.

## Data

Nemotron is three JSONL files of recorded agent conversations in OpenAI chat
format with tool calls. It has no timing fields.

| File | Size | Contents | Typical length (median) |
| --- | --- | --- | --- |
| `search.jsonl` | 0.6 GB | multi-hop web research, 1 tool (`web-search`) | 25 messages, 11 tool calls |
| `interactive_agent.jsonl` | 6.3 GB | customer-service agent following a policy, many tools | 11 messages, 2 tool calls |
| `tool_calling.jsonl` | 14.9 GB | general tool use (e.g. Wolfram) | 7 messages, 2 tool calls |

`scripts/prepare_data.py` turns them into Parquet tables of trajectories,
events, prediction examples with remaining-work targets, and LLM calls, plus an
`audit.json`. A run is usable only if it wrote `_SUCCESS`.

## Baseline simulation

`scripts/simulate.py` replays recorded programs on a simulated server and
compares scheduling policies. Times come from token counts and assumed rates,
so results are **simulation estimates**.

- **FCFS:** each LLM call is served in the order it became ready.
- **Agentix-style:** each call is ranked by the LLM service its whole program
  has already received, so long-running programs give way to short ones. This is
  our reading of the rule in Luo et al. (NSDI '26), not the Agentix runtime.
- **SSJF (perfect length):** the waiting call with the shortest output runs
  first, per call and without preemption, after Qiu et al. (AIOps '24).
- **SSJF (noisy):** the same, with random error added to each length.
- **Perfect information:** the program with the least total LLM work left, over
  all its future calls, runs first when a slot is free. A
  reference for what a flawless remaining-work predictor could do.

Both SSJF versions rank calls by the **recorded output length, not a trained
predictor**, so the perfect-length version is an upper bound on real SSJF.

```bash
python scripts/simulate.py data/processed/slice-v2 --output data/results/slice-v2-baseline-ssjf.json
```

Mean response time in seconds on the first slice (5 trials of 500 programs, 8
server slots):

| Load | FCFS | Agentix-style | SSJF (perfect length) | SSJF (noisy) | Perfect information |
| --- | --- | --- | --- | --- | --- |
| batch | 2429.7 | 2247.0 | 1736.8 | 1939.1 | 1176.3 |
| 0.5 | 80.8 | 80.8 | 80.7 | 80.7 | 80.5 |
| 0.8 | 89.4 | 88.8 | 86.9 | 87.8 | 85.0 |
| 0.95 | 157.9 | 153.8 | 126.1 | 140.0 | 112.2 |

When all programs arrive at once, the Agentix-style policy is about 8% better
than FCFS, noisy SSJF about 20%, and perfect-length SSJF about 29%. Under
streaming arrivals the Agentix-style policy makes little difference.
Perfect information beats perfect-length SSJF at every load (52% better than
FCFS in batch): knowing a whole program's remaining work helps more than knowing
one call's length.

**Changed on Dec 2:** no policy interrupts a running call any more. Before, the
Agentix-style and perfect-information policies could, at no cost. A finished call
also used to keep its slot if the program's next call was ready at once, so that
call was never ranked again. Numbers written before Dec 2 (such as the milestone
report's) use the old rules.

## Predictors and the proposed scheduler

`scripts/train_predictors.py` trains remaining-work predictors on CPU, each
predicting a program's remaining LLM time and remaining tool calls before every
LLM call:

- **Step-conditional mean:** the average remaining work at each step index.
- **Trees:** gradient-boosted trees (LightGBM, Huber loss on log(1+y)) on the
  progress features.
- **Trees + text:** the same trees with the user request added as TF-IDF
  features reduced to 64 numbers. The BERT model in the proposal is not trained yet.

`simulate.py` then schedules by those predictions: the program with the least
predicted remaining LLM time runs first, with the prediction either refreshed
before **every step** (the proposed method) or made **once** at arrival and then
counted down. No policy interrupts a running call.
The time each prediction takes is measured and added before the call joins the
queue; it holds no server slot.

On a Mac, LightGBM needs OpenMP: run `brew install libomp` first.

```bash
python scripts/train_predictors.py data/processed/slice-30k-v2 data/predictions/slice-30k-v2
python scripts/simulate.py data/processed/slice-30k-v2 --split test \
    --predictions gbt=data/predictions/slice-30k-v2/gbt.parquet \
                  text=data/predictions/slice-30k-v2/gbt-text.parquet \
    --loads batch 0.8 0.9 0.95 --trials 20 --versus fcfs plas static:gbt ssjf
```

Results on a larger slice (the first 12,000 rows of each Nemotron file, 29,968
conversations; 141,258 training examples;
2,769 held-out test programs). Kendall tau for remaining LLM time on the test
split is 0.05 for the step-conditional mean, 0.49 for the trees, and 0.51 for
trees + text. Mean response time in seconds on the test programs (20 trials of
500 programs, 8 slots):

| Load | FCFS | Agentix-style | SSJF (perfect length) | Trees, once | Trees, every step | Trees + text, every step | Perfect information |
| --- | --- | --- | --- | --- | --- | --- | --- |
| batch | 1985.7 | 1832.4 | 1387.3 | 1282.6 | 1203.1 | 1159.2 | 952.3 |
| 0.8 | 80.6 | 79.4 | 77.2 | 77.0 | 76.7 | 76.6 | 75.4 |
| 0.9 | 104.3 | 94.8 | 86.7 | 88.1 | 86.9 | 86.1 | 81.7 |
| 0.95 | 136.5 | 123.1 | 103.3 | 105.3 | 101.5 | 101.1 | 93.6 |

Trees that predict every step, compared directly on the same trials (negative is
faster; ranges are 95%):

| Load | Against Agentix-style | Against predicting once | Against SSJF, perfect length |
| --- | --- | --- | --- |
| batch | -629.3 ± 13.7 s (-34.3%) | -79.5 ± 14.9 s (-6.2%) | -184.2 ± 11.4 s (-13.3%) |
| 0.8 | -2.7 ± 1.0 s (-3.3%) | -0.2 ± 0.2 s (-0.3%) | -0.5 ± 0.3 s (-0.7%) |
| 0.9 | -7.9 ± 3.5 s (-8.3%) | -1.3 ± 0.9 s (-1.4%) | +0.1 ± 2.6 s (+0.2%) |
| 0.95 | -21.6 ± 7.7 s (-17.5%) | -3.7 ± 1.7 s (-3.6%) | -1.8 ± 1.2 s (-1.8%) |

- **Ours beats Agentix-style** at every load tested.
- **Every step beats once** at loads batch, 0.9, and 0.95. At 0.8 the gain is
  about 0.3%.
- **Against perfect-length SSJF** the trees win in batch, are ahead by about 2% at
  0.95, and tie at 0.9.
- **Prediction time is small:** 0.055 ms for the trees and 0.9 ms for trees +
  text (one row, one Mac; one CPU thread for the trees). If each prediction took 100 ms
  (`--predict-latency gbt=0.1`), predicting every step would be slower than
  predicting once at load 0.8, and still faster at 0.95.

- **Any prediction time has a small cost.** When a user follows up at once, the
  program loses its free slot while it waits for a guess. Even 1 microsecond has
  this effect, so it comes from the slot rule more than from the predictor.

The slowest tasks are less clear. This is the p95 response time in seconds (95%
of programs finish at least this fast). Ours is better than Agentix-style at
every load, but worse than perfect-length SSJF:

| Load | FCFS | Agentix-style | SSJF (perfect length) | Trees, once | Trees, every step | Perfect information |
| --- | --- | --- | --- | --- | --- | --- |
| batch | 3545.5 | 3457.5 | 3164.3 | 3259.1 | 3205.8 | 2967.1 |
| 0.8 | 242.7 | 260.0 | 235.6 | 241.4 | 242.2 | 238.8 |
| 0.9 | 319.8 | 340.5 | 268.9 | 303.3 | 289.9 | 268.1 |
| 0.95 | 398.9 | 514.8 | 335.0 | 370.9 | 348.4 | 317.9 |

Limits: these are simulation estimates with assumed token speeds, and the
remaining-time label is built from those speeds. The slice is not a random
sample. Trials reuse the same 2,769 test programs, so the ranges may be too
narrow. The trees can tell the long search tasks apart by tool name, so part of
the gain depends on the mix of subsets. SSJF is charged no prediction time.

## Measured token speeds

**These results use the old rules.** In the two result tables in this section, some
policies could interrupt a running call, and prediction time was not counted. Do
not compare them with the tables above. Rerun them once the final timing data is
ready.

The tables above assume 5,000 prefill and 50 decode tokens per second. On Dec 2
we timed `Qwen/Qwen2.5-1.5B-Instruct` on a CloudLab `c240g5` node (one Tesla
P100, 12 GB) with `scripts/profile_torch.py`: plain PyTorch 2.4 at half
precision, no serving engine. vLLM does not run on the P100 (0.34 and 0.6.3
both fail), so treat these as a lower bound on speed.

| Requests at once | Prefill tokens/s per request | Decode tokens/s per request |
| --- | --- | --- |
| 1 | 1,771 | 19.3 |
| 4 | 510 | 16.2 |
| 8 | 275 | 15.0 |
| 16 | 145 | 13.0 |

The longest prompts ran out of memory at 8 and 16 at once, so those rows are
fitted on shorter prompts. Rerunning the 8-slot simulation with the 8-at-once
row (`--prefill-tps 275 --decode-tps 15`), predictors retrained to match, gives
this mean response time in seconds on the same test programs:

| Load | FCFS | Agentix-style | SSJF (perfect length) | Trees, once | Trees, every step | Trees + text, every step | Perfect information |
| --- | --- | --- | --- | --- | --- | --- | --- |
| batch | 9264.1 | 8520.8 | 7391.9 | 6073.0 | 5575.4 | 5425.1 | 4444.8 |
| 0.5 | 331.1 | 330.0 | 331.0 | 329.1 | 329.0 | 329.1 | 328.7 |
| 0.8 | 415.4 | 403.0 | 401.3 | 384.8 | 384.3 | 381.8 | 375.5 |
| 0.95 | 600.7 | 538.0 | 521.8 | 461.0 | 451.4 | 451.5 | 421.5 |

At these speeds re-reading the context dominates each call. `--prefix-cache`
(on both scripts) charges a program's later calls only for the context added
since its previous call, which is 17% of all context tokens on the test split:

| Load | FCFS | Agentix-style | SSJF (perfect length) | Trees, once | Trees, every step | Trees + text, every step | Perfect information |
| --- | --- | --- | --- | --- | --- | --- | --- |
| batch | 6970.4 | 6439.9 | 4767.7 | 4411.1 | 4116.0 | 3980.4 | 3262.9 |
| 0.5 | 199.8 | 199.6 | 199.7 | 198.9 | 199.0 | 199.1 | 198.8 |
| 0.8 | 244.5 | 241.6 | 236.4 | 228.9 | 227.5 | 227.4 | 224.1 |
| 0.95 | 399.9 | 379.1 | 319.8 | 293.7 | 282.7 | 282.1 | 262.0 |

The ordering of the policies is the same in all three settings. The cache is
assumed never to be evicted, and the 8-at-once speeds are applied at every load.

## Next steps

- Report p95 slowdown for the predictors.
- Break down prediction error per step and on held-out domains.
- Add plain "predict once" (no countdown).
- Train the BERT predictor from the proposal.
- Train a per-call output-length predictor for a real SSJF baseline.
- Measure speeds with vLLM and `scripts/profile_llm.py` on a GPU it supports
  (CloudLab `d7525` has an A30), then retrain and rerun.
- Ingest more of the corpus; the CloudLab dataset has to be recreated first.

## More detail

- [docs/baseline.md](docs/baseline.md): policy definitions, full results, assumptions, and measuring token speeds with `scripts/profile_llm.py`.
- [docs/gpu-session.md](docs/gpu-session.md): the plan for a GPU session on a CloudLab `c240g5` node, written for Nov 13; the reservation details in it are out of date.
- [docs/cloudlab.md](docs/cloudlab.md): CloudLab profile, experiments, downloading the data, and running ingestion there.
- [docs/ingestion.md](docs/ingestion.md): table semantics, features, targets, and splits.
- [docs/agentix.md](docs/agentix.md): Agentix compatibility and the recorded replay export.
- [docs/proposal.md](docs/proposal.md): the project proposal.
