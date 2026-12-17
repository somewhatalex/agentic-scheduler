# Scheduling LLM Agents by Re-Predicting Remaining Work at Every Step

Jonathan Ding and Alex Zhang

Many LLM agents share one server. When a slot opens, our scheduler runs the waiting task
it predicts has the **least work left**, and it makes that prediction again after **every
step** of the task. We test the idea by replaying recorded agent conversations on a
simulated server. No model is run, so all times are simulated seconds, and no GPU is needed.

![Mean task time for each scheduler](figures/mean-time.png)

At 95% server load, tasks take 24.8% less time than with first come, first served, and
about 6% less than with our versions of Agentix and SSJF. All numbers are in
[RESULTS.md](RESULTS.md).

## How to run it

You need Python 3.10 or newer, about 3 GB of free disk space, and an internet connection.
There is nothing to compile: the code is all Python. Run every command from the top folder
of the repo.

### 1. Get the code and install the packages

```bash
git clone https://github.com/somewhatalex/agentic-scheduler
cd agentic-scheduler
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

On a Mac, run `brew install libomp` first. LightGBM needs it.

### 2. Check that the install works

```bash
python -m unittest discover -s tests
```

This takes under a minute and should end with `OK`.

### 3. Download the data

The data is the first 12,000 rows of each of the three files of NVIDIA's
[Nemotron-SFT-Agentic-v2](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2)
dataset, about 1 GB. No account or token is needed.

```bash
mkdir -p data/raw
for f in search interactive_agent tool_calling; do
  curl -sL "https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2/resolve/main/data/$f.jsonl" \
    | head -n 12000 > data/raw/$f.jsonl
done
```

### 4. Prepare the data

```bash
python scripts/prepare_data.py data/raw data/processed
```

This takes about a minute and writes the tables that the next step reads.

### 5. Run the experiments

```bash
python scripts/run_experiments.py data/processed results-new
```

This trains the predictor and simulates every scheduler in every setting. It takes about
30 minutes on a laptop and writes small JSON files into `results-new`.

### 6. Draw the charts

```bash
python scripts/make_figures.py results-new figures-new
```

Compare `figures-new/mean-time.png` with the chart at the top of this page. Small
differences are expected, because the time one prediction takes is measured on your machine.

## If something goes wrong

- **A script says a folder already exists.** The scripts do not overwrite old output. Before
  rerunning step 4, delete `data/processed`. Before rerunning step 5, delete `results-new`
  and `data/predictions`.
- **LightGBM fails to load on a Mac.** Run `brew install libomp`.

## What is in this repo

| Path | What it is |
| --- | --- |
| `scripts/prepare_data.py` | Turns the raw dataset into tables (step 4) |
| `scripts/run_experiments.py` | Runs every experiment, using the scripts below (step 5) |
| `scripts/train_predictors.py` | Trains the predictors |
| `scripts/simulate.py` | The simulated server and every scheduler |
| `scripts/analyze_progress.py` | Compares steps done with steps left |
| `scripts/make_figures.py` | Draws the charts (step 6) |
| `scripts/make_demo_data.py` | Writes a tiny fake dataset for the tests |
| `tests/` | Automated tests |
| `results/`, `figures/` | Our result files and charts |
| `RESULTS.md` | Every result, with its limits |
