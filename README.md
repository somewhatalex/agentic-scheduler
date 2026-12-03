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

### Results

Simulated average time to finish a task, in seconds, at the measured speeds below (20
trials of 500 test tasks, 8 slots, no prefix cache). SSJF knows the true reply lengths.

| Load | FCFS | Agentix-style | SSJF | Trees, once | **Trees, every step (ours)** | Trees + text, every step | Perfect guesses |
| --- | --- | --- | --- | --- | --- | --- | --- |
| All at once | 9,203.9 | 8,323.0 | 7,527.7 | 6,000.0 | 5,515.3 | 5,336.7 | 4,418.7 |
| 80% busy | 421.9 | 404.8 | 404.2 | 391.9 | 391.4 | 390.3 | 383.7 |
| 90% busy | 524.6 | 476.1 | 463.0 | 435.7 | 433.7 | 428.7 | 412.4 |
| 95% busy | 695.3 | 598.4 | 562.1 | 515.1 | 504.7 | 500.4 | 466.8 |

Trees that guess every step (ours) against each rival (negative is faster):

| Load | Against Agentix-style | Against guessing once | Against SSJF |
| --- | --- | --- | --- |
| All at once | -2,807.7 ± 73.2 s (-33.7%) | -484.7 ± 72.4 s (-8.1%) | -2,012.4 ± 94.0 s (-26.7%) |
| 80% busy | -13.5 ± 5.5 s (-3.3%) | -0.5 ± 1.2 s (-0.1%) | -12.9 ± 4.5 s (-3.2%) |
| 90% busy | -42.5 ± 20.0 s (-8.9%) | -2.0 ± 1.9 s (-0.5%) | -29.3 ± 7.5 s (-6.3%) |
| 95% busy | -93.7 ± 31.9 s (-15.7%) | -10.5 ± 6.6 s (-2.0%) | -57.4 ± 12.8 s (-10.2%) |

- **Guessing every step beats guessing once,** mostly when the server is very busy. At
  80% busy it is too close to call.
- **The lead over SSJF depends on the prefix cache.** At 95% busy it is 10.2% without the
  cache and 1.9% with it.
- **Agentix-style uses a first cutoff tuned on validation tasks** (4 s, not the default 2 s).
- **For the slowest tasks (p95),** ours beats Agentix-style at every load but is mixed
  against SSJF.

Ranking score (Kendall tau) for remaining time at these speeds: 0.14 for the step mean,
0.56 for the trees, and 0.59 for trees + text.

[docs/results.md](docs/results.md) has the cache results, the slowest tasks, the cutoff
choice, the limits, and the commands to reproduce everything.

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

- Report p95 slowdown for the predictors.
- Test with the real data mix (about 1% search).
- Break down prediction error per step and on held-out domains.
- Add plain "predict once" (no countdown).
- Train the BERT predictor from the proposal.
- Train a per-call output-length predictor for a real SSJF baseline.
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
