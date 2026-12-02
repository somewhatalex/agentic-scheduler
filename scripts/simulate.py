#!/usr/bin/env python3
"""Scheduling simulator for recorded agent programs (CPU only; no model is run).

Replays complete programs from a schema-version-2 ingestion run on a simulated
LLM server with a fixed number of slots and compares scheduling policies on
identical programs, arrivals, and sampled external waits.

Every time in the output is a SIMULATION ESTIMATE. The dataset has no timing
fields, so this script assumes:

* LLM service per call = context_tokens / prefill_tps + output_tokens / decode_tps.
  Output tokens are the recorded reasoning + content tokens plus an estimate
  for the serialized tool-call payload (characters / 4), which the recorded
  counts omit.
* Each slot serves one call at full speed; batching slowdown is not modelled.
* A tool batch waits for the slowest of its results; each result's latency is
  lognormal. A follow-up user message waits a constant think time.
* External waits release the slot. Only plas interrupts running calls, unless
  --preempt is given. Preemption is free (no KV-cache cost).

Policies:

* fcfs    Call-level first-come, first-served, the usual serving default.
* plas    Agentix-style program-level attained service: calls are ranked by
          the LLM service their whole program has received, discretized into
          queue levels with geometric thresholds, FCFS within a level, and
          preemption when a running call crosses into a lower level. This is
          our reading of the paper's rule, not the Agentix runtime, and it has
          no anti-starvation promotion.
* ssjf    SSJF-style (Qiu et al., AIOps '24): the waiting call with the shortest
          predicted output runs first, without preemption and without looking
          at its program. No trained predictor exists yet, so the prediction is
          the recorded output length: an upper bound on what SSJF could do.
* ssjf-noisy  The same with multiplicative lognormal error on each predicted
          length (--ssjf-noise-sigma), standing in for an imperfect predictor.
          The error level is our assumption, not the paper's measured accuracy.
* step:NAME    The proposed scheduler, for a predictions file given as
          --predictions NAME=FILE: the program with the least predicted
          remaining LLM service runs first. The prediction is refreshed before
          every call of the program and counts down while that call runs.
* static:NAME  The same predictor used once: only the prediction made before
          the program's first call, counting down with attained service.
          Neither interrupts a running call unless --preempt is given.
          Both wait for the predictor (see --predict-latency): step before every
          call, static before the first. Waiting for it holds no slot.
* oracle  Shortest remaining program service with perfect information, under
          the same slot rule as step:NAME. A reference, not a global optimum.
"""

import argparse
import bisect
import heapq
import json
import math
import random
import statistics
import sys
from pathlib import Path

POLICIES = ("fcfs", "plas", "ssjf", "ssjf-noisy", "oracle")
PREDICTION_FIELD = {"ssjf": 2, "ssjf-noisy": 3}
EPS = 1e-9
# Two-sided 95% Student t critical values by degrees of freedom.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
       8: 2.306, 9: 2.262, 10: 2.228, 15: 2.131, 20: 2.086, 30: 2.042}


def plas_thresholds(base_s, ratio, levels):
    return [base_s * ratio ** i for i in range(levels - 1)]


def simulate(programs, policy, slots, thresholds=(), *, preempt=False, predict_s=None):
    """Run one policy and return each program's finish time.

    `programs` is a list of dicts with `arrival` (seconds) and `calls`, a list
    of (wait_before_s, service_s) tuples in execution order. The wait happens
    before the call becomes ready and does not hold a slot. The SSJF policies
    also need each call's predicted output length: tuple item 2 for `ssjf` and
    item 3 for `ssjf-noisy`. `step:NAME` and `static:NAME` read tuple item 4, a
    dict from predictor name to the predicted remaining program service in
    seconds, made before that call.

    A running call is never interrupted by `step:NAME`, `static:NAME` or
    `oracle` unless `preempt` is true. `plas` always interrupts, as its rule
    requires; `fcfs` and the SSJF policies never do.

    `predict_s` maps a predictor name to the seconds one prediction takes. It
    delays a call from joining the queue and holds no slot: before every call
    for `step:NAME`, before the first call only for `static:NAME`.
    """
    mode, _, predictor = policy.partition(":")
    if policy not in POLICIES and not (mode in ("step", "static") and predictor):
        raise ValueError(f"unknown policy: {policy}")
    predict_cost = (predict_s or {}).get(predictor, 0.0)
    count = len(programs)
    index = [0] * count          # current call
    remaining = [0.0] * count    # service left in the current call
    attained = [0.0] * count     # LLM service the program has received
    future = [sum(c[1] for c in p["calls"]) for p in programs]  # service not yet started
    ready_at = [0.0] * count
    finish = [None] * count
    pending = []                 # (time the next call becomes ready, program)
    for pid, program in enumerate(programs):
        if not program["calls"]:
            raise ValueError("a program needs at least one call")
        heapq.heappush(pending, (program["arrival"] + program["calls"][0][0] + predict_cost, pid))
    active, running, now = set(), [], 0.0
    holding = set()              # programs holding a slot, for non-preemptive policies

    def level(pid):
        return bisect.bisect_right(thresholds, attained[pid] + EPS)

    def key(pid):
        if policy == "fcfs":
            return (ready_at[pid], pid)
        if policy == "plas":
            return (level(pid), ready_at[pid], pid)
        if policy in PREDICTION_FIELD:
            predicted = programs[pid]["calls"][index[pid]][PREDICTION_FIELD[policy]]
            return (pid not in holding, predicted, ready_at[pid], pid)
        waiting = not preempt and pid not in holding  # running calls rank first
        if mode == "step":
            call = programs[pid]["calls"][index[pid]]
            used = call[1] - remaining[pid]
            return (waiting, max(call[4][predictor] - used, 0.0), ready_at[pid], pid)
        if mode == "static":
            first = programs[pid]["calls"][0][4][predictor]
            return (waiting, max(first - attained[pid], 0.0), ready_at[pid], pid)
        return (waiting, remaining[pid] + future[pid], ready_at[pid], pid)

    while pending or active:
        step = math.inf
        if pending:
            step = pending[0][0] - now
        for pid in running:
            step = min(step, remaining[pid])
            if policy == "plas" and level(pid) < len(thresholds):
                step = min(step, thresholds[level(pid)] - attained[pid])
        step = max(step, 0.0)
        now += step
        for pid in running:
            remaining[pid] -= step
            attained[pid] += step
        for pid in [p for p in running if remaining[p] <= EPS]:
            active.discard(pid)
            holding.discard(pid)  # its next call must compete for a slot again
            index[pid] += 1
            calls = programs[pid]["calls"]
            if index[pid] == len(calls):
                finish[pid] = now
            else:
                cost = predict_cost if mode == "step" else 0.0
                heapq.heappush(pending, (now + calls[index[pid]][0] + cost, pid))
        while pending and pending[0][0] <= now + EPS:
            _, pid = heapq.heappop(pending)
            service = programs[pid]["calls"][index[pid]][1]
            remaining[pid] = service
            future[pid] -= service
            ready_at[pid] = now
            active.add(pid)
        running = heapq.nsmallest(slots, active, key=key)
        holding = set(running)
    return finish


def load_programs(processed, *, split=None, subsets=None):
    """Read complete programs as {program_id, subset, calls: [token facts]}."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    processed = Path(processed)
    if not (processed / "_SUCCESS").exists():
        raise SystemExit(f"{processed} is not a completed ingestion run")
    calls = pq.read_table(processed / "calls.parquet", columns=[
        "program_id", "call_id", "subset", "split", "prefix_end", "interrupt_message_indices",
        "recorded_context_tokens", "recorded_output_tokens", "program_complete"])
    mask = calls["program_complete"]
    if split:
        mask = pc.and_(mask, pc.equal(calls["split"], split))
    if subsets:
        mask = pc.and_(mask, pc.is_in(calls["subset"], value_set=__import__("pyarrow").array(subsets)))
    calls = calls.filter(mask).to_pylist()
    wanted = {row["program_id"] for row in calls}
    events = pq.read_table(processed / "events.parquet", columns=[
        "trajectory_id", "message_index", "role", "tool_calls_json"]).to_pylist()
    roles, payload_chars = {}, {}
    for event in events:
        if event["trajectory_id"] in wanted:
            where = (event["trajectory_id"], event["message_index"])
            roles[where] = event["role"]
            if event["role"] == "assistant" and event["tool_calls_json"]:
                payload_chars[where] = sum(
                    len(call.get("name") or "") + len(call.get("arguments") or "")
                    for call in json.loads(event["tool_calls_json"]))
    programs = {}
    skipped = set()
    for row in calls:  # ingestion order is execution order within a program
        pid = row["program_id"]
        if row["recorded_context_tokens"] is None or row["recorded_output_tokens"] is None:
            skipped.add(pid)
            continue
        interrupts = [roles[(pid, i)] for i in row["interrupt_message_indices"]]
        program = programs.setdefault(pid, {"program_id": pid, "subset": row["subset"],
                                            "split": row["split"], "calls": []})
        program["calls"].append({
            "call_id": row["call_id"],
            "context_tokens": row["recorded_context_tokens"],
            "output_tokens": row["recorded_output_tokens"]
                             + payload_chars.get((pid, row["prefix_end"]), 0) // 4,
            "tool_results": interrupts.count("tool"),
            "user_followup": bool(program["calls"]) and "user" in interrupts,
        })
    return [p for pid, p in programs.items() if pid not in skipped], len(skipped)


def apply_timing(program, *, prefill_tps, decode_tps, tool_median_s, tool_sigma,
                 user_think_s, ssjf_noise_sigma, seed, predictions=None):
    """Turn token facts into (wait_s, service_s, output_tokens, noisy_output_tokens,
    {predictor name: predicted remaining program service}).

    `predictions` maps a predictor name to {call_id: seconds}; every call of the
    program must have a prediction.

    Draws depend only on the seed and program, so every policy sees the same ones.
    """
    rng = random.Random(f"{seed}:{program['program_id']}")
    noise = random.Random(f"{seed}:ssjf:{program['program_id']}")
    timed = []
    for call in program["calls"]:
        wait = max((rng.lognormvariate(math.log(tool_median_s), tool_sigma)
                    for _ in range(call["tool_results"])), default=0.0)
        if call["user_followup"]:
            wait += user_think_s
        service = call_service_s(call, prefill_tps, decode_tps)
        timed.append((wait, service, call["output_tokens"],
                      call["output_tokens"] * noise.lognormvariate(0.0, ssjf_noise_sigma),
                      {name: by_call[call["call_id"]]
                       for name, by_call in (predictions or {}).items()}))
    return timed


def call_service_s(call, prefill_tps, decode_tps):
    return call["context_tokens"] / prefill_tps + call["output_tokens"] / decode_tps


def write_predictions(path, columns, predict_s):
    """Write a predictions table that records the seconds one prediction took."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.table(columns).replace_schema_metadata({"predict_s": repr(predict_s)}), path)


def read_predictions(path):
    """Read ({call_id: predicted remaining program service in seconds}, seconds
    one prediction took or None if the file does not record it)."""
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["call_id", "pred_remaining_service_s"])
    measured = (table.schema.metadata or {}).get(b"predict_s")
    return (dict(zip(table["call_id"].to_pylist(),
                     table["pred_remaining_service_s"].to_pylist())),
            None if measured is None else float(measured))


def resolve_predict_s(measured, overrides):
    """Apply NAME=SECONDS overrides to the measured seconds per prediction."""
    resolved = dict(measured)
    for item in overrides:
        name, _, text = item.partition("=")
        if name not in resolved:
            raise SystemExit(f"--predict-latency {item}: no predictions named {name!r}")
        try:
            seconds = float(text)
        except ValueError:
            seconds = math.nan
        if not (math.isfinite(seconds) and seconds >= 0):
            raise SystemExit(f"--predict-latency {item}: needs a number of seconds, 0 or more")
        resolved[name] = seconds
    for name, seconds in resolved.items():
        if seconds is not None and not (math.isfinite(seconds) and seconds >= 0):
            raise SystemExit(f"predictions {name!r} record an impossible prediction time: "
                             f"{seconds}")
        if seconds is None:
            raise SystemExit(f"predictions {name!r} record no prediction time; rerun "
                             f"train_predictors.py or pass --predict-latency {name}=SECONDS")
    return resolved


def percentile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1)]


def mean_ci(values):
    mean = statistics.fmean(values)
    if len(values) < 2:
        return mean, None
    df = len(values) - 1
    t = T95.get(df) or T95[max(k for k in T95 if k <= df)]
    return mean, t * statistics.stdev(values) / math.sqrt(len(values))


def parse_predictions(items):
    """Turn NAME=FILE items into {name: file}."""
    files = {}
    for item in items:
        name, _, path = item.partition("=")
        if not name or not path:
            raise SystemExit(f"--predictions {item}: needs NAME=FILE")
        if name in files:
            raise SystemExit(f"--predictions {item}: the name {name!r} is used twice")
        files[name] = path
    return files


def choose_policies(policies, predictors):
    """Add step:NAME and static:NAME for each predictor and drop repeats, which
    would pair the wrong trials."""
    added = [f"{mode}:{name}" for name in predictors for mode in ("step", "static")]
    for policy in policies:
        if policy not in POLICIES and policy not in added:
            raise SystemExit(f"--policies {policy}: unknown policy, or no --predictions for it")
    return list(dict.fromkeys([*policies, *added]))


def check_versus(versus, policies):
    """Return the policies to compare with: by default FCFS, if it is being run."""
    if versus is None:
        return ["fcfs"] if "fcfs" in policies else []
    for policy in versus:
        if policy not in policies:
            raise SystemExit(f"--versus {policy}: that policy is not being run")
    return versus


def run_experiment(pool, args):
    thresholds = plas_thresholds(args.plas_base_s, args.plas_ratio, args.plas_levels)
    results = []
    for load in args.loads:
        per_trial = {policy: [] for policy in args.policies}
        for trial in range(args.trials):
            rng = random.Random(f"{args.seed}:{load}:{trial}")
            chosen = rng.sample(pool, min(args.programs, len(pool)))
            mean_service = statistics.fmean(sum(c[1] for c in p["calls"]) for p in chosen)
            clock, programs = 0.0, []
            for program in chosen:
                if load != "batch":
                    clock += rng.expovariate(float(load) * args.slots / mean_service)
                programs.append({"arrival": clock, "calls": program["calls"]})
            alone = [sum(c[0] + c[1] for c in p["calls"]) for p in programs]
            for policy in args.policies:
                finish = simulate(programs, policy, args.slots, thresholds,
                                  preempt=args.preempt, predict_s=args.predict_s)
                response = [f - p["arrival"] for f, p in zip(finish, programs)]
                per_trial[policy].append({
                    "mean_response_s": statistics.fmean(response),
                    "p95_response_s": percentile(response, 0.95),
                    "p95_slowdown": percentile([r / a for r, a in zip(response, alone)], 0.95),
                })
        for policy in args.policies:
            row = {"load": load, "policy": policy, "trials": args.trials}
            for metric in ("mean_response_s", "p95_response_s", "p95_slowdown"):
                row[metric] = statistics.fmean(t[metric] for t in per_trial[policy])
            row["versus"] = {}
            for other in args.versus:
                if other != policy:
                    diffs = [t["mean_response_s"] - b["mean_response_s"]
                             for t, b in zip(per_trial[policy], per_trial[other])]
                    mean, ci = mean_ci(diffs)
                    row["versus"][other] = {"mean_s": mean, "ci95_s": ci}
            results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("processed", help="schema-version-2 ingestion output directory")
    parser.add_argument("--output", help="write results and settings to this new JSON file")
    parser.add_argument("--policies", nargs="+", default=list(POLICIES),
                        help="any of: " + ", ".join(POLICIES) + ", step:NAME, static:NAME")
    parser.add_argument("--predictions", nargs="+", default=[], metavar="NAME=FILE",
                        help="predictions written by train_predictors.py; adds the "
                             "step:NAME and static:NAME policies. Use with --split test.")
    parser.add_argument("--predict-latency", nargs="+", default=[], metavar="NAME=SECONDS",
                        help="seconds one prediction takes, replacing the time measured "
                             "by train_predictors.py")
    parser.add_argument("--loads", nargs="+", default=["batch", "0.5", "0.8", "0.95"],
                        help="'batch' (all arrive at 0) or an offered LLM load in (0, 1)")
    parser.add_argument("--programs", type=int, default=500, help="programs per trial")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--slots", type=int, default=8, help="concurrent calls on the server")
    parser.add_argument("--split", choices=["train", "validation", "test"])
    parser.add_argument("--subsets", nargs="+")
    parser.add_argument("--prefill-tps", type=float, default=5000.0)
    parser.add_argument("--decode-tps", type=float, default=50.0)
    parser.add_argument("--tool-median-s", type=float, default=1.0)
    parser.add_argument("--tool-sigma", type=float, default=1.0)
    parser.add_argument("--user-think-s", type=float, default=0.0)
    parser.add_argument("--ssjf-noise-sigma", type=float, default=1.0,
                        help="sigma of the lognormal error on ssjf-noisy predictions")
    parser.add_argument("--versus", nargs="+", metavar="POLICY",
                        help="report each policy's paired difference in mean response "
                             "time from these policies (default: fcfs)")
    parser.add_argument("--preempt", action="store_true",
                        help="let step:NAME, static:NAME and oracle interrupt a running "
                             "call for free; by default they wait for a free slot")
    parser.add_argument("--plas-base-s", type=float, default=2.0,
                        help="attained service at which a program leaves the top queue")
    parser.add_argument("--plas-ratio", type=float, default=2.0)
    parser.add_argument("--plas-levels", type=int, default=8)
    parser.add_argument("--seed", type=int, default=585)
    args = parser.parse_args()
    if args.output and Path(args.output).exists():
        raise SystemExit(f"{args.output} already exists")

    files = parse_predictions(args.predictions)
    args.policies = choose_policies(args.policies, files)
    predictions, measured = {}, {}
    for name, path in files.items():
        predictions[name], measured[name] = read_predictions(path)
    args.versus = check_versus(args.versus, args.policies)
    args.predict_s = resolve_predict_s(measured, args.predict_latency)
    pool, skipped = load_programs(args.processed, split=args.split, subsets=args.subsets)
    if not pool:
        raise SystemExit("no complete programs matched")
    for program in pool:
        program["calls"] = apply_timing(
            program, prefill_tps=args.prefill_tps, decode_tps=args.decode_tps,
            tool_median_s=args.tool_median_s, tool_sigma=args.tool_sigma,
            user_think_s=args.user_think_s, ssjf_noise_sigma=args.ssjf_noise_sigma,
            seed=args.seed, predictions=predictions)
    results = run_experiment(pool, args)

    print(f"{len(pool)} complete programs available ({skipped} skipped for missing token counts); "
          f"{min(args.programs, len(pool))} per trial, {args.trials} trials, {args.slots} slots")
    print("Simulation estimates under assumed timing; see --help.\n")
    print(f"{'load':>6} {'policy':>16} {'mean resp s':>12} {'p95 resp s':>11} "
          f"{'p95 slowdown':>13}"
          + "".join(f" {'vs ' + other + ' s (95% CI)':>28}" for other in args.versus))
    for row in results:
        versus = ""
        for other in args.versus:
            cell = ""
            if other in row["versus"]:
                difference = row["versus"][other]
                cell = f"{difference['mean_s']:+.1f}"
                if difference["ci95_s"] is not None:
                    cell += f" ± {difference['ci95_s']:.1f}"
            versus += f" {cell:>28}"
        print(f"{row['load']:>6} {row['policy']:>16} {row['mean_response_s']:>12.1f} "
              f"{row['p95_response_s']:>11.1f} {row['p95_slowdown']:>13.1f}{versus}")
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(
            {"settings": vars(args), "programs_available": len(pool), "results": results}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
