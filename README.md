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
predicted remaining LLM time runs first. The prediction is refreshed before **every
step** (the proposed method), made **once** at arrival, or made once and **counted down**. No policy interrupts a running call.
The time each prediction takes is measured and added before the call joins the
queue; it holds no server slot.

On a Mac, LightGBM needs OpenMP: run `brew install libomp` first.

### Results

Simulated average time to finish a task, in seconds, with the **real data mix** at the
measured speeds below (20 trials of 500 test tasks, 8 slots, no prefix cache). SSJF is a
stand-in: one version knows the true reply lengths, and the other adds made-up errors.

| Load | FCFS | Agentix-style | SSJF, true lengths | SSJF, made-up errors | Trees, once | Trees, once + countdown | **Trees, every step (ours)** | Trees + text, every step | Perfect guesses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 5,559.7 | 5,200.2 | 4,871.3 | 5,138.0 | 5,331.6 | 5,338.0 | 3,996.6 | 3,798.0 | 2,941.2 |
| 80% busy | 255.7 | 239.2 | 239.3 | 243.9 | 245.3 | 251.7 | 234.7 | 234.7 | 230.1 |
| 90% busy | 325.0 | 276.4 | 275.9 | 286.6 | 286.5 | 296.3 | 264.3 | 263.7 | 250.8 |
| 95% busy | 377.9 | 302.8 | 300.8 | 315.2 | 327.9 | 341.4 | 284.2 | 282.0 | 263.6 |

Trees that guess every step (ours) against each rival (negative is faster):

| Load | Agentix-style | Guess once | Guess once + countdown | SSJF, true lengths | SSJF, made-up errors |
| --- | --- | --- | --- | --- | --- |
| All at once | -1,203.6 ± 20.7 s (-23.1%) | -1,335.0 ± 108.6 s (-25.0%) | -1,341.3 ± 109.8 s (-25.1%) | -874.7 ± 71.4 s (-18.0%) | -1,141.4 ± 63.5 s (-22.2%) |
| 80% busy | -4.5 ± 1.4 s (-1.9%) | -10.5 ± 4.6 s (-4.3%) | -17.0 ± 6.6 s (-6.7%) | -4.5 ± 2.3 s (-1.9%) | -9.2 ± 3.9 s (-3.8%) |
| 90% busy | -12.2 ± 4.0 s (-4.4%) | -22.2 ± 6.5 s (-7.8%) | -32.0 ± 8.7 s (-10.8%) | -11.7 ± 3.8 s (-4.2%) | -22.3 ± 7.0 s (-7.8%) |
| 95% busy | -18.6 ± 6.4 s (-6.1%) | -43.7 ± 22.2 s (-13.3%) | -57.2 ± 22.3 s (-16.8%) | -16.6 ± 8.1 s (-5.5%) | -31.1 ± 12.9 s (-9.9%) |

- **Guessing every step beats guessing once:** 13.3% less time at 95% busy, and
  16.8% against guessing once and counting down.
- **Against countdown, almost all of the gain comes from tool-calling tasks** (71% of the
  real mix).
- **SSJF with true lengths beats ours when all tasks are customer service.**
- **The lead over SSJF is smaller with the prefix cache:** 2.5% at 95% busy.
- **Agentix-style uses a first cutoff tuned on validation tasks** (32 s, not the default 2 s).

[docs/results.md](docs/results.md) has the cache, each task type, the slowest tasks,
prediction scores by step and type, the limits, and the commands to reproduce everything.

## Measured token speeds

The baseline tables near the top assume 5,000 prefill and 50 decode tokens per second.
The results just above use the 8-at-once row below. On Dec 2 we timed
`Qwen/Qwen2.5-1.5B-Instruct` on a CloudLab `c240g5` node (one Tesla P100, 12 GB)
with `scripts/profile_torch.py`: plain PyTorch 2.4 at half precision, no serving engine, synthetic prompts of 256 to 4,096 tokens with 128
tokens decoded after each.

| Requests at once | Prefill tokens/s per request | Decode tokens/s per request |
| --- | --- | --- |
| 1 | 1,771 | 19.3 |
| 4 | 510 | 16.2 |
| 8 | 275 | 15.0 |
| 16 | 145 | 13.0 |

Limits: vLLM does not run on the P100 (0.34 and 0.6.3 both fail), so these are
a lower bound on what a serving engine would reach. The longest prompts ran out
of memory at 8 and 16 at once, so those rows are fitted on shorter prompts.
Decoding slows as the prompt grows (at 4 at once, from 18.9 tokens/s at 256
tokens to 9.6 at 4,096); the table gives the median.

## Next steps

- Test on held-out domains and held-out search tasks.
- Try other tool delays, and use real ones if we can get them.
- Skipped for now: the BERT predictor and a trained SSJF. Say so in the report.
- Measure speeds with vLLM and `scripts/profile_llm.py` on a GPU it supports
  (CloudLab `d7525` has an A30), then retrain and rerun.
- Ingest more of the corpus; the CloudLab dataset has to be recreated first.

## More detail

- [docs/results.md](docs/results.md): the current results and how to reproduce them.
- [docs/baseline.md](docs/baseline.md): policy definitions, full results, assumptions, and measuring token speeds with `scripts/profile_llm.py`.
- [docs/gpu-session.md](docs/gpu-session.md): the plan for a GPU session on a CloudLab `c240g5` node, written for Nov 13; the reservation details in it are out of date.
- [docs/cloudlab.md](docs/cloudlab.md): CloudLab profile, experiments, downloading the data, and running ingestion there.
- [docs/ingestion.md](docs/ingestion.md): table semantics, features, targets, and splits.
- [docs/agentix.md](docs/agentix.md): Agentix compatibility and the recorded replay export.
- [docs/proposal.md](docs/proposal.md): the project proposal.
