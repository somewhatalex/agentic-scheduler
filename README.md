# agentic-scheduler

**Step-Level Remaining-Work Prediction for Scheduling LLM Agents** (CSE 585)

Many AI agents share one server. When a spot opens, our scheduler runs the waiting task it
thinks has the **least work left**. After **every step**, it guesses again. We test that idea by
replaying recorded agent sessions on a simulated server. No model runs, so all times are
**simulated**.

![Average time to finish a task for each scheduler](docs/figures/mean-time.png)

## What we found

Real data mix, measured speeds, no cache:

- **Guessing every step helps.** At 95% busy, tasks take **13.3% less time** than with one guess.
- **It beats the other schedulers,** but by less: 6.1% over Agentix-style and 5.5% over SSJF with
  true lengths, at 95% busy.
- **Almost all of the gain over "guess once, count down" comes from tool-calling tasks** (71% of the mix).

![Percent less time with ours than with each rival, by load](docs/figures/gain-by-load.png)

## Where it falls short

- **A whole new kind of task breaks it.** If it never trained on search, it takes 8.9% longer than
  first come, first served at 95% busy. New customer-service topics are fine.
- **Slow tools shrink the lead.** At 60 s per tool, it ties SSJF.
- **SSJF with true lengths wins** when all tasks are customer service.
- **BERT and a trained SSJF are not built.** SSJF here is a stand-in, and tool delays are guesses.

| | |
| --- | --- |
| ![Scores and gains on unseen tasks](docs/figures/unseen.png) | ![Gain over rivals for several tool delays](docs/figures/tool-delay.png) |
| ![Average steps left by steps done](docs/figures/steps-left.png) | ![Gain over each rival for each kind of task](docs/figures/by-type.png) |

All numbers, charts, and limits: **[docs/results.md](docs/results.md)**.

## Quick start

No GPU, model, or Hugging Face token is needed. Python 3.10+.

```bash
python3 -m venv venv && source venv/bin/activate
python -m pip install -r requirements.txt        # on a Mac: brew install libomp first
python -m unittest discover -s tests -v
python scripts/make_demo_data.py data/raw/demo
python scripts/prepare_data.py data/raw/demo data/processed/demo-v2 --strict
python scripts/inspect_processed.py data/processed/demo-v2
```

To rebuild every result and chart, follow [Reproduce](docs/results.md#reproduce). Output folders
must be new. `data/` is gitignored, so do not commit data files.

## What is in this repo

| Folder or file | What it holds |
| --- | --- |
| `scripts/prepare_data.py` | Turns the Nemotron files into tables ([ingestion.md](docs/ingestion.md)) |
| `scripts/train_predictors.py` | Trains the step average and the trees |
| `scripts/simulate.py` | Simulates the server and every scheduler |
| `scripts/run_experiments.py` | Runs every experiment and saves small result files |
| `scripts/make_figures.py` | Draws every chart |
| `results/` | The numbers behind the charts |
| `docs/figures/` | The charts |
| `tests/` | Automated tests |

## More detail

- [docs/results.md](docs/results.md): results, limits, and how to reproduce them
- [docs/plan.md](docs/plan.md): work plan and what is left
- [docs/data-and-predictors.md](docs/data-and-predictors.md): the dataset and how the predictors work
- [docs/baseline.md](docs/baseline.md): what each scheduler does, and the older baseline
- [docs/speeds.md](docs/speeds.md): measured model speeds
- [docs/agentix.md](docs/agentix.md): Agentix and the recorded replay export
- [docs/proposal.md](docs/proposal.md): the project proposal
- [docs/cloudlab.md](docs/cloudlab.md) and [docs/gpu-session.md](docs/gpu-session.md): CloudLab notes
  (the GPU session dates are out of date)
