# Measured model speeds (Dec 2, 2026)

The simulator turns tokens into seconds with two speeds: **reading** (prefill) and
**writing** (decode). The main results use the **8-requests-at-once** row below, because
the simulated server has 8 slots.

Jonathan timed `Qwen/Qwen2.5-1.5B-Instruct` on a CloudLab `c240g5` node (one Tesla P100,
12 GB) with `scripts/profile_torch.py`: plain PyTorch 2.4 at half precision, no serving
engine, synthetic prompts of 256 to 4,096 tokens, with 128 tokens decoded after each.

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

## Better speeds later

Measure with vLLM and `scripts/profile_llm.py` on a GPU it supports (CloudLab `d7525` has
an A30), then retrain and rerun with `scripts/run_experiments.py`.

The older baseline tables in [baseline.md](baseline.md) assume 5,000 reading and 50 writing
tokens per second.
