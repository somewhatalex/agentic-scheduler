# Data and predictors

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
