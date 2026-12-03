#!/usr/bin/env python3
"""Train remaining-work predictors on an ingestion run (CPU only).

Each example is the moment before one LLM call of a complete program. Two
targets are predicted from the progress features listed in audit.json:

* remaining_service_s   LLM service the program still needs, this call
                        included, under the simulator's timing model. It
                        depends on --prefill-tps, --decode-tps and
                        --prefix-cache, so pass the same values to simulate.py.
* remaining_tool_calls  Tool calls the program has yet to issue.

Predictors, both fitted on log(1+y) using the train split only:

* step-mean  The mean target at each program step index.
* gbt        Gradient-boosted trees (LightGBM, Huber loss), early-stopped on
             the validation split.
* gbt-text   The same trees with the current user request added: TF-IDF of
             its words and word pairs, reduced to --text-components numbers
             by truncated SVD. Both are fitted on train requests only.
             --text-components 0 skips it.

The time one prediction takes is measured on one row at a time from the test
split: the median of up to 200, on one CPU thread for the trees. For gbt-text
it includes TF-IDF and SVD. Building the progress features is not timed.

The output directory gets metrics.json (test-split scores overall, by step, and
by subset) and, per predictor, a Parquet file of remaining-service predictions
for every call, which simulate.py reads with --predictions NAME=FILE, each with
its measured time. Only test-split predictions are out of sample.

--hold-out-subsets and --hold-out-domains keep whole task types or domains out of
training and validation, to test on kinds of tasks the predictor never saw. Their
test tasks are scored apart in metrics.json and listed in
held_out_test_programs.txt, which simulate.py reads with --only.
"""

import argparse
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulate import call_service_s, load_programs, write_predictions  # noqa: E402

TARGETS = ("remaining_service_s", "remaining_tool_calls")


def median_call_s(predict, inputs):
    """Median seconds `predict` takes on one input, after one untimed warm-up call."""
    predict(inputs[0])
    times = []
    for item in inputs:
        start = time.perf_counter()
        predict(item)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def choose_domains(domains, share, seed):
    """Pick this share of the distinct domains at random (the same ones each time)."""
    names = sorted({d for d in domains if d is not None})
    order = np.random.default_rng(seed).permutation(len(names))
    return sorted(names[i] for i in order[:round(share * len(names))])


def hold_out(split, subset, domains, held_subsets, held_domains):
    """Take whole subsets or domains out of training and validation.

    Returns a new split array, where held-out train and validation rows become
    "held-out", and a mask of every held-out row (its test rows stay "test")."""
    unknown = set(held_subsets) - set(subset.tolist())
    if unknown:
        raise SystemExit(f"--hold-out-subsets: no such subset: {', '.join(sorted(unknown))}")
    held_domains = set(held_domains)
    held = np.isin(subset, list(held_subsets)) | np.array([d in held_domains for d in domains])
    new = split.astype(object)
    new[held & (split != "test")] = "held-out"
    return new.astype(str), held


def load_examples(processed, prefill_tps, decode_tps, prefix_cache=False, *,
                  hold_out_subsets=(), hold_out_domains=0.0, seed=585):
    """Return feature names and a dict of aligned arrays, one row per call."""
    import pyarrow.parquet as pq

    processed = Path(processed)
    features = json.loads((processed / "audit.json").read_text())["feature_columns"]
    programs, _ = load_programs(processed)
    remaining = {}
    for program in programs:
        left = 0.0
        for call in reversed(program["calls"]):
            left += call_service_s(call, prefill_tps, decode_tps, prefix_cache)
            remaining[call["call_id"]] = left
    table = pq.read_table(processed / "examples.parquet", columns=[
        "call_id", "trajectory_id", "split", "subset", "request_message_index",
        "y_program_remaining_tool_calls", *features])
    rows = [row for row in table.to_pylist() if row["call_id"] in remaining]
    if len(rows) != len(remaining):
        raise SystemExit(f"{len(remaining) - len(rows)} calls of complete programs have no example")
    data = {
        "call_id": [row["call_id"] for row in rows],
        "program": np.array([row["trajectory_id"] for row in rows]),
        "request": [(row["trajectory_id"], row["request_message_index"]) for row in rows],
        "split": np.array([row["split"] for row in rows]),
        "subset": np.array([row["subset"] for row in rows]),
        "remaining_service_s": np.array([remaining[row["call_id"]] for row in rows]),
        "remaining_tool_calls": np.array(
            [row["y_program_remaining_tool_calls"] for row in rows], dtype=float),
    }
    trajectories = pq.read_table(processed / "trajectories.parquet",
                                 columns=["trajectory_id", "domain"])
    domain_of = dict(zip(trajectories["trajectory_id"].to_pylist(),
                         trajectories["domain"].to_pylist()))
    domains = [domain_of[program] for program in data["program"].tolist()]
    data["held_domains"] = choose_domains(domains, hold_out_domains, seed)
    data["split"], data["held"] = hold_out(data["split"], data["subset"], domains,
                                           hold_out_subsets, data["held_domains"])
    train = data["split"] == "train"
    tools = sorted({row["last_tool_name"] for row, keep in zip(rows, train)
                    if keep and row["last_tool_name"] is not None})
    code = {name: i for i, name in enumerate(tools)}
    matrix = np.empty((len(rows), len(features)))
    for j, name in enumerate(features):
        for i, row in enumerate(rows):
            value = row[name]
            if name == "last_tool_name":  # unseen or absent tools count as missing
                matrix[i, j] = code.get(value, np.nan)
            else:
                matrix[i, j] = np.nan if value is None else float(value)
    data["X"] = matrix
    return features, data


def text_features(processed, data, train, components, seed):
    """TF-IDF + SVD of each example's current user request, fitted on train requests.

    Returns the reduced rows, each example's request text, and a function that
    turns one request text into its reduced row."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    events = pq.read_table(Path(processed) / "events.parquet",
                           columns=["trajectory_id", "message_index", "role", "content"])
    events = events.filter(pc.equal(events["role"], "user")).to_pylist()
    wanted = set(data["request"])
    text = {(e["trajectory_id"], e["message_index"]): e["content"] or "" for e in events
            if (e["trajectory_id"], e["message_index"]) in wanted}
    requests = sorted(wanted)
    in_train = {key for key, keep in zip(data["request"], train) if keep}
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=50000,
                                 sublinear_tf=True)
    svd = TruncatedSVD(n_components=components, random_state=seed)
    svd.fit(vectorizer.fit_transform([text[key] for key in requests if key in in_train]))
    reduced = svd.transform(vectorizer.transform([text[key] for key in requests]))
    row_of = {key: i for i, key in enumerate(requests)}
    return (reduced[[row_of[key] for key in data["request"]]],
            [text[key] for key in data["request"]],
            lambda request: svd.transform(vectorizer.transform([request])))


def fit_step_mean(data, target, train):
    steps = data["X"][:, data["features"].index("program_step_index")]
    logs = np.log1p(data[target])
    sums, counts = defaultdict(float), defaultdict(int)
    for step, value in zip(steps[train], logs[train]):
        sums[step] += value
        counts[step] += 1
    fallback = logs[train].mean()  # steps never seen in training
    means = {s: np.expm1(sums[s] / counts[s]) for s in sums}
    fallback = np.expm1(fallback)
    return (np.array([means.get(s, fallback) for s in steps]),
            lambda row: means.get(data["X"][row][data["features"].index("program_step_index")],
                                  fallback))


def fit_gbt(data, target, train, validation, seed, extra=None, embed=None):
    import lightgbm as lgb

    logs = np.log1p(data[target])
    categorical = [data["features"].index("last_tool_name")]
    names = list(data["features"])
    X = data["X"]
    if extra is not None:
        X = np.hstack([X, extra])
        names += [f"text_{i}" for i in range(extra.shape[1])]
    model = lgb.LGBMRegressor(
        objective="huber", n_estimators=3000, learning_rate=0.05, num_leaves=63,
        min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=seed, verbose=-1)
    model.fit(X[train], logs[train], eval_X=X[validation], eval_y=logs[validation],
              categorical_feature=categorical,
              callbacks=[lgb.early_stopping(100, verbose=False)])
    importance = dict(zip(names, (int(v) for v in model.feature_importances_)))

    def predict_one(row):
        features = data["X"][row:row + 1]
        if embed is not None:
            features = np.hstack([features, embed(row)])
        return max(np.expm1(model.booster_.predict(features, num_threads=1)[0]), 0.0)

    return (np.clip(np.expm1(model.predict(X)), 0.0, None), model.best_iteration_, importance,
            predict_one)


def evaluate(truth, predicted, programs):
    """MAE and RMSLE averaged within each program first, then across programs,
    so long programs do not dominate; Kendall tau-b over all examples."""
    from scipy.stats import kendalltau

    absolute = np.abs(predicted - truth)
    squared_log = (np.log1p(predicted) - np.log1p(truth)) ** 2
    _, inverse = np.unique(programs, return_inverse=True)
    per_program = np.bincount(inverse)
    return {
        "mae": float((np.bincount(inverse, absolute) / per_program).mean()),
        "rmsle": float(np.sqrt((np.bincount(inverse, squared_log) / per_program).mean())),
        "kendall_tau_b": float(kendalltau(truth, predicted).statistic),
    }


def step_group(index):
    """Name the group of a zero-based step index: 1 to 5 alone, then 6-10 and 11+."""
    return str(index + 1) if index < 5 else "6-10" if index < 10 else "11+"


def breakdown(truth, predicted, programs, groups):
    """Score each group of examples on its own. A ranking score that is undefined,
    because every truth or every prediction in the group is equal, becomes None."""
    scores = {}
    for group in np.unique(groups):
        keep = groups == group
        scores[str(group)] = {"examples": int(keep.sum()),
                              **evaluate(truth[keep], predicted[keep], programs[keep])}
        if math.isnan(scores[str(group)]["kendall_tau_b"]):
            scores[str(group)]["kendall_tau_b"] = None
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("processed", help="schema-version-2 ingestion output directory")
    parser.add_argument("output", help="new directory for predictions and metrics")
    parser.add_argument("--prefill-tps", type=float, default=5000.0)
    parser.add_argument("--decode-tps", type=float, default=50.0)
    parser.add_argument("--prefix-cache", action="store_true",
                        help="charge prefill only for context added since the program's previous call")
    parser.add_argument("--text-components", type=int, default=64,
                        help="SVD size for the request text in gbt-text; 0 skips it")
    parser.add_argument("--hold-out-subsets", nargs="+", default=[], metavar="SUBSET",
                        help="do not train on these subsets; score them on the test split")
    parser.add_argument("--hold-out-domains", type=float, default=0.0, metavar="SHARE",
                        help="do not train on this share of the customer-service domains")
    parser.add_argument("--seed", type=int, default=585)
    args = parser.parse_args()
    if not 0 <= args.hold_out_domains < 1:
        raise SystemExit("--hold-out-domains: needs a share from 0 up to 1")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)

    features, data = load_examples(args.processed, args.prefill_tps, args.decode_tps,
                                   args.prefix_cache, hold_out_subsets=args.hold_out_subsets,
                                   hold_out_domains=args.hold_out_domains, seed=args.seed)
    data["features"] = features
    train, validation, test = (data["split"] == s for s in ("train", "validation", "test"))
    text = None
    if args.text_components:
        text, requests, embed_text = text_features(
            args.processed, data, train, args.text_components, args.seed)
    timed_rows = np.random.default_rng(args.seed).permutation(np.flatnonzero(test))[:200].tolist()
    report = {"settings": vars(args), "features": features,
              "examples": {s: int((data["split"] == s).sum()) for s in ("train", "validation", "test")},
              "test_programs": int(len(set(data["program"][test]))), "metrics": {},
              "by_step": {}, "by_subset": {}, "predict_s": {}}
    held = test & data["held"]
    if args.hold_out_subsets or args.hold_out_domains:
        if not held.any():
            raise SystemExit("nothing is left to test on the held-out tasks")
        report["held_out"] = {"domains": data["held_domains"], "metrics": {},
                              "test_programs": int(len(set(data["program"][held])))}
        (output / "held_out_test_programs.txt").write_text(
            "\n".join(sorted(set(data["program"][held].tolist()))) + "\n")
    steps = data["X"][:, features.index("program_step_index")]
    groups = {"by_step": np.array([step_group(int(i)) for i in steps]), "by_subset": data["subset"]}
    print(f"examples: {report['examples']}; test programs: {report['test_programs']}\n")
    print(f"{'target':>21} {'predictor':>10} {'MAE':>8} {'RMSLE':>7} {'Kendall tau':>12}")
    for target in TARGETS:
        predictions, predict_one = {}, {}
        predictions["step-mean"], predict_one["step-mean"] = fit_step_mean(data, target, train)
        predictions["gbt"], trees, importance, predict_one["gbt"] = fit_gbt(data, target, train, validation, args.seed)
        report[f"gbt_{target}"] = {"trees": trees, "split_counts": importance}
        if text is not None:
            predictions["gbt-text"], trees, importance, predict_one["gbt-text"] = fit_gbt(
                data, target, train, validation, args.seed, extra=text,
                embed=lambda row: embed_text(requests[row]))
            report[f"gbt-text_{target}"] = {"trees": trees, "split_counts": importance}
        for name, predicted in predictions.items():
            metrics = evaluate(data[target][test], predicted[test], data["program"][test])
            report["metrics"][f"{target}/{name}"] = metrics
            if "held_out" in report:
                report["held_out"]["metrics"][f"{target}/{name}"] = evaluate(
                    data[target][held], predicted[held], data["program"][held])
            for by, group in groups.items():
                report[by][f"{target}/{name}"] = breakdown(
                    data[target][test], predicted[test], data["program"][test], group[test])
            print(f"{target:>21} {name:>10} {metrics['mae']:>8.2f} {metrics['rmsle']:>7.3f} "
                  f"{metrics['kendall_tau_b']:>12.3f}")
            if target == "remaining_service_s":
                report["predict_s"][name] = median_call_s(predict_one[name], timed_rows)
                write_predictions(output / f"{name}.parquet", {
                    "call_id": data["call_id"], "split": data["split"],
                    "remaining_service_s": data[target],
                    "pred_remaining_service_s": predicted}, report["predict_s"][name])
    (output / "metrics.json").write_text(json.dumps(report, indent=2))
    print("\nmedian time for one prediction: " + ", ".join(
        f"{name} {seconds * 1000:.3f} ms" for name, seconds in report["predict_s"].items()))
    print(f"\nwrote {output}/ (MAE in seconds or tool calls; test split, averaged per program)")


if __name__ == "__main__":
    main()
