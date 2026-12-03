#!/usr/bin/env python3
"""Run every experiment in docs/results.md and save the results as small JSON files.

    python scripts/run_experiments.py data/processed/slice-30k-v2 results

It trains the predictors, picks the Agentix-style cutoff for each setting on
VALIDATION tasks, and then runs every scheduler on TEST tasks. Predictions go to
WORK (default data/predictions/experiments). Both folders must be new. This takes
about 15 minutes on a laptop and runs no agent model.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CUTOFFS = ["0.5", "1", "2", "4", "8", "16", "32", "64", "128", "256"]
MEASURED = ["--prefill-tps", "275", "--decode-tps", "15"]
MIX = ["--mix", "search=5968", "interactive_agent=278880", "tool_calling=707052"]
LOADS = ["batch", "0.8", "0.9", "0.95"]
TRIALS = ["--trials", "20"]

# Predictor runs: name -> flags for train_predictors.py.
TRAINING = {
    "nocache": MEASURED,
    "cache": [*MEASURED, "--prefix-cache"],
    "guessed": [],
    "unseen-search": [*MEASURED, "--hold-out-subsets", "search"],
    "unseen-domains": [*MEASURED, "--hold-out-domains", "0.2"],
}


def experiments():
    """Name -> predictor run, simulator flags, loads, and flags that pick the tasks."""
    table = {
        "real-nocache": ("nocache", [], LOADS, MIX),
        "real-cache": ("cache", ["--prefix-cache"], LOADS, MIX),
        "sample-nocache": ("nocache", [], LOADS, []),
        "sample-cache": ("cache", ["--prefix-cache"], LOADS, []),
        "guessed": ("guessed", None, LOADS, []),
    }
    for subset in ("tool_calling", "interactive_agent", "search"):
        table[f"type-{subset}"] = ("nocache", [], ["0.8", "0.95"], ["--subsets", subset])
    for median in ("0.1", "1", "5", "20", "60"):
        table[f"delay-{median}"] = ("nocache", ["--tool-median-s", median], ["batch", "0.95"], MIX)
    for spread in ("0", "2"):
        table[f"spread-{spread}"] = ("nocache", ["--tool-sigma", spread], ["batch", "0.95"], MIX)
    for name, subset in (("search", "search"), ("domains", "interactive_agent")):
        table[f"unseen-{name}"] = (f"unseen-{name}", [], ["batch", "0.8", "0.95"],
                                   ["--subsets", subset])
    return table


def share_of_fcfs(rows):
    """Agentix-style's mean time as a share of FCFS's, averaged over the loads."""
    mean = {(row["load"], row["policy"]): row["mean_response_s"] for row in rows}
    loads = {load for load, _ in mean}
    return sum(mean[load, "plas"] / mean[load, "fcfs"] for load in loads) / len(loads)


def best_cutoff(shares):
    return min(shares, key=lambda cutoff: (shares[cutoff], float(cutoff)))


def score_programs(table, program_of, programs):
    """Score a predictions table (column name -> list) on these programs only."""
    import numpy as np

    from train_predictors import evaluate

    keep = [i for i, call in enumerate(table["call_id"]) if program_of.get(call) in programs]
    truth = np.array([table["remaining_service_s"][i] for i in keep])
    predicted = np.array([table["pred_remaining_service_s"][i] for i in keep])
    return {"examples": len(keep),
            **evaluate(truth, predicted, [program_of[table["call_id"][i]] for i in keep])}


def score_unseen(processed, work):
    """Score trees that trained on a kind of task, and trees that never saw it, on
    the same held-out test tasks."""
    import pyarrow.parquet as pq

    from simulate import load_programs

    program_of = {call["call_id"]: program["program_id"]
                  for program in load_programs(processed, split="test")[0]
                  for call in program["calls"]}
    scores = {}
    for name in ("search", "domains"):
        folder = work / f"unseen-{name}"
        programs = set((folder / "held_out_test_programs.txt").read_text().split())
        scores[name] = {"test_programs": len(programs)}
        for label, source in (("seen", work / "nocache"), ("unseen", folder)):
            table = pq.read_table(source / "gbt.parquet").to_pydict()
            scores[name][label] = score_programs(table, program_of, programs)
    return scores


def run(script, *args):
    done = subprocess.run([sys.executable, str(HERE / script), *map(str, args)],
                          capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"{script} {' '.join(map(str, args))}\n{done.stderr}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("processed", help="schema-version-2 ingestion output directory")
    parser.add_argument("output", help="new directory for the result files")
    parser.add_argument("--work", default="data/predictions/experiments",
                        help="new directory for trained predictions")
    parser.add_argument("--jobs", type=int, default=4, help="simulations to run at once")
    args = parser.parse_args()
    output, work = Path(args.output), Path(args.work)
    output.mkdir(parents=True, exist_ok=False)
    work.mkdir(parents=True, exist_ok=False)

    for name, flags in TRAINING.items():  # one at a time: prediction time is measured
        print(f"training {name}", flush=True)
        run("train_predictors.py", args.processed, work / name, *flags)
        metrics = json.loads((work / name / "metrics.json").read_text())
        for key in ("features", "settings"):
            metrics.pop(key)
        for key in [k for k in metrics if k.startswith("gbt")]:
            metrics.pop(key)  # split counts
        (output / f"scores-{name}.json").write_text(json.dumps(metrics, indent=2))
    (output / "unseen-scores.json").write_text(
        json.dumps(score_unseen(args.processed, work), indent=2))
    run("analyze_progress.py", args.processed, output / "progress.json")

    def simulate(name, pool, flags):
        predictor, extra, loads, tasks = experiments()[name]
        speeds = [] if extra is None else MEASURED
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "result.json"
            run("simulate.py", args.processed, *speeds, *(extra or []), *tasks, *TRIALS,
                "--loads", *loads, "--split", pool, "--output", path, *flags)
            return json.loads(path.read_text())

    with ThreadPoolExecutor(args.jobs) as pool:
        print("choosing Agentix cutoffs on validation tasks", flush=True)
        jobs = {(name, cutoff): pool.submit(
                    simulate, name, "validation",
                    ["--policies", "fcfs", "plas", "--plas-base-s", cutoff])
                for name in experiments() for cutoff in CUTOFFS}
        shares = {name: {c: share_of_fcfs(jobs[name, c].result()["results"]) for c in CUTOFFS}
                  for name in experiments()}
        best = {name: best_cutoff(shares[name]) for name in shares}
        (output / "cutoffs.json").write_text(json.dumps({"share_of_fcfs": shares, "best": best},
                                                        indent=2))

        def test(name):
            predictor = experiments()[name][0]
            flags = ["--plas-base-s", best[name],
                     "--policies", "fcfs", "plas", "ssjf", "ssjf-noisy", "oracle"]
            if name.startswith("unseen-"):
                held = work / predictor / "held_out_test_programs.txt"
                tasks = len(held.read_text().split())
                # At most half the tasks per trial, so trials are not near copies.
                flags += ["--only", held, "--programs", min(200, tasks // 2), "--predictions",
                          f"seen={work / 'nocache' / 'gbt.parquet'}",
                          f"unseen={work / predictor / 'gbt.parquet'}",
                          "--versus", "fcfs", "plas", "ssjf", "once:unseen", "static:unseen",
                          "step:seen"]
            else:
                flags += ["--ready-tau", "20", "--predictions",
                          f"mean={work / predictor / 'step-mean.parquet'}",
                          f"gbt={work / predictor / 'gbt.parquet'}",
                          f"text={work / predictor / 'gbt-text.parquet'}",
                          "--versus", "fcfs", "plas", "once:gbt", "static:gbt", "ssjf",
                          "ssjf-noisy"]
            return simulate(name, "test", flags)

        print("running the test tasks", flush=True)
        for name, result in zip(experiments(), pool.map(test, experiments())):
            (output / f"{name}.json").write_text(json.dumps(result, indent=2))
    print(f"wrote {output}/")


if __name__ == "__main__":
    main()
