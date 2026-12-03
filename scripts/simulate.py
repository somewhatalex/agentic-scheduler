#!/usr/bin/env python3
"""Scheduling simulator for recorded agent programs (CPU only; no model is run).

Replays complete programs from a schema-version-2 ingestion run on a simulated
LLM server with a fixed number of slots and compares scheduling policies on
identical programs, arrivals, and sampled external waits.

Every time in the output is a SIMULATION ESTIMATE. The dataset has no timing
fields, so this script assumes:

* LLM service per call = context_tokens / prefill_tps + output_tokens / decode_tps.
  With --prefix-cache, a program's later calls are charged prefill only for the
  context added since its previous call (the server is assumed to keep the
  earlier context cached, however long the program waited in between).
  Output tokens are the recorded reasoning + content tokens plus an estimate
  for the serialized tool-call payload (characters / 4), which the recorded
  counts omit.
* Each slot serves one call at full speed; batching slowdown is not modelled.
* A tool batch waits for the slowest of its results; each result's latency is
  lognormal. A follow-up user message waits a constant think time.
* External waits release the slot. No policy interrupts a running call.

Policies:

* fcfs    Call-level first-come, first-served, the usual serving default.
* plas    Agentix-style program-level attained service: calls are ranked by
          the LLM service their whole program has received, discretized into
          queue levels with geometric thresholds, FCFS within a level. This is
          our reading of the paper's rule, not the Agentix runtime: it never
          interrupts a running call and has no anti-starvation promotion.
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
* once:NAME  Plain predict-once: the same first prediction, never updated and
          never counted down.
          All three wait for the predictor (see --predict-latency): step before
          every call, static and once before the first. Waiting holds no slot.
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
MODES = ("step", "static", "once")  # ways to use a predictor
PREDICTION_FIELD = {"ssjf": 2, "ssjf-noisy": 3}
EPS = 1e-9
# Two-sided 95% Student t critical values by degrees of freedom.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
       8: 2.306, 9: 2.262, 10: 2.228, 15: 2.131, 20: 2.086, 30: 2.042}


def plas_thresholds(base_s, ratio, levels):
    return [base_s * ratio ** i for i in range(levels - 1)]


def simulate(programs, policy, slots, thresholds=(), *, predict_s=None, observe=None):
    """Run one policy and return each program's finish time.

    `programs` is a list of dicts with `arrival` (seconds) and `calls`, a list
    of (wait_before_s, service_s) tuples in execution order. The wait happens
    before the call becomes ready and does not hold a slot. The SSJF policies
    also need each call's predicted output length: tuple item 2 for `ssjf` and
    item 3 for `ssjf-noisy`. `step:NAME`, `static:NAME`, and `once:NAME` read
    tuple item 4, a dict from predictor name to the predicted remaining program
    service in seconds, made before that call.

    A call is ranked only while it waits: no policy interrupts a running call.

    `predict_s` maps a predictor name to the seconds one prediction takes. It
    delays a call from joining the queue and holds no slot: before every call
    for `step:NAME`, before the first call only for `static:NAME` and `once:NAME`.

    `observe(waiting, rank)` is called whenever a free slot must choose among
    waiting programs that cannot all start. `rank(policy, program)` gives how
    any policy would rank a waiting program at that moment (lowest first).
    """
    mode, _, predictor = policy.partition(":")
    if policy not in POLICIES and not (mode in MODES and predictor):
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
    holding = set()              # programs holding a slot

    def level(pid):
        return bisect.bisect_right(thresholds, attained[pid] + EPS)

    def rank(policy, pid):
        mode, _, predictor = policy.partition(":")
        call = programs[pid]["calls"][index[pid]]
        if policy == "fcfs":
            return 0.0
        if policy == "plas":
            return level(pid)
        if policy in PREDICTION_FIELD:
            return call[PREDICTION_FIELD[policy]]
        if mode == "step":
            return call[4][predictor]
        if mode == "static":
            return max(programs[pid]["calls"][0][4][predictor] - attained[pid], 0.0)
        if mode == "once":
            return programs[pid]["calls"][0][4][predictor]
        return remaining[pid] + future[pid]

    def key(pid):  # running calls keep their slots; waiting calls are ranked
        if pid in holding:
            return (0, 0.0, 0.0, pid)
        return (1, rank(policy, pid), ready_at[pid], pid)

    while pending or active:
        step = math.inf
        if pending:
            step = pending[0][0] - now
        for pid in running:
            step = min(step, remaining[pid])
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
        if observe and len(active) > slots > len(holding):
            observe(active - holding, rank)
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
        previous = program["calls"][-1]["context_tokens"] if program["calls"] else 0
        program["calls"].append({
            "call_id": row["call_id"],
            "context_tokens": row["recorded_context_tokens"],
            "new_context_tokens": max(0, row["recorded_context_tokens"] - previous),
            "output_tokens": row["recorded_output_tokens"]
                             + payload_chars.get((pid, row["prefix_end"]), 0) // 4,
            "tool_results": interrupts.count("tool"),
            "user_followup": bool(program["calls"]) and "user" in interrupts,
        })
    return [p for pid, p in programs.items() if pid not in skipped], len(skipped)


def apply_timing(program, *, prefill_tps, decode_tps, tool_median_s, tool_sigma,
                 user_think_s, ssjf_noise_sigma, seed, predictions=None, prefix_cache=False):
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
        service = call_service_s(call, prefill_tps, decode_tps, prefix_cache)
        timed.append((wait, service, call["output_tokens"],
                      call["output_tokens"] * noise.lognormvariate(0.0, ssjf_noise_sigma),
                      {name: by_call[call["call_id"]]
                       for name, by_call in (predictions or {}).items()}))
    return timed


def call_service_s(call, prefill_tps, decode_tps, prefix_cache=False):
    context = call["new_context_tokens" if prefix_cache else "context_tokens"]
    return context / prefill_tps + call["output_tokens"] / decode_tps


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


def parse_mix(items):
    """Turn SUBSET=SHARE items into {subset: share}, or None if there are none."""
    mix = {}
    for item in items:
        name, _, text = item.partition("=")
        try:
            share = float(text)
        except ValueError:
            share = math.nan
        if not name or not (math.isfinite(share) and share > 0):
            raise SystemExit(f"--mix {item}: needs SUBSET=SHARE, with a share above 0")
        if name in mix:
            raise SystemExit(f"--mix {item}: {name!r} is given twice")
        mix[name] = share
    return mix or None


def choose_programs(rng, pool, count, mix):
    """Draw `count` programs at random: from the whole pool, or with each subset's
    number set by its share in `mix` (largest remainders rounded up)."""
    if mix is None:
        return rng.sample(pool, min(count, len(pool)))
    exact = {name: count * share / sum(mix.values()) for name, share in mix.items()}
    numbers = {name: int(value) for name, value in exact.items()}
    by_remainder = sorted(mix, key=lambda name: numbers[name] - exact[name])
    for name in by_remainder[:count - sum(numbers.values())]:
        numbers[name] += 1
    chosen = []
    for name, number in numbers.items():
        programs = [p for p in pool if p["subset"] == name]
        if not programs or number > len(programs):
            raise SystemExit(f"--mix: needs {number} {name!r} programs, but the pool has "
                             f"{len(programs)}")
        chosen += rng.sample(programs, number)
    rng.shuffle(chosen)  # arrivals follow this order
    return chosen


def choose_policies(policies, predictors):
    """Add step:NAME, static:NAME, and once:NAME for each predictor and drop
    repeats, which would pair the wrong trials."""
    added = [f"{mode}:{name}" for name in predictors for mode in MODES]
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


def ready_tau(programs, policies, slots, thresholds, every):
    """Score each policy's ranking of the waiting programs against their true
    remaining service, with Kendall's tau-b, at every `every`-th real choice.

    The waiting lines come from an FCFS run, so every policy is scored on the same
    ones. A ranking that treats all waiting programs alike scores 0. Returns
    {policy: mean tau}; FCFS ranks by waiting time and is not scored.
    """
    from scipy.stats import kendalltau

    scores = {policy: [] for policy in policies if policy != "fcfs"}
    choices = 0

    def observe(waiting, rank):
        nonlocal choices
        choices += 1
        if (choices - 1) % every:
            return
        waiting = sorted(waiting)
        truth = [rank("oracle", pid) for pid in waiting]
        if len(set(truth)) < 2:
            return
        for policy, taus in scores.items():
            ranks = [rank(policy, pid) for pid in waiting]
            taus.append(float(kendalltau(ranks, truth).statistic) if len(set(ranks)) > 1 else 0.0)

    simulate(programs, "fcfs", slots, thresholds, observe=observe)
    return {policy: statistics.fmean(taus) for policy, taus in scores.items() if taus}


def run_experiment(pool, args):
    thresholds = plas_thresholds(args.plas_base_s, args.plas_ratio, args.plas_levels)
    results = []
    for load in args.loads:
        per_trial = {policy: [] for policy in args.policies}
        taus = {policy: [] for policy in args.policies}
        for trial in range(args.trials):
            rng = random.Random(f"{args.seed}:{load}:{trial}")
            chosen = choose_programs(rng, pool, args.programs, args.mix)
            mean_service = statistics.fmean(sum(c[1] for c in p["calls"]) for p in chosen)
            clock, programs = 0.0, []
            for program in chosen:
                if load != "batch":
                    clock += rng.expovariate(float(load) * args.slots / mean_service)
                programs.append({"arrival": clock, "calls": program["calls"]})
            if args.ready_tau:
                for policy, tau in ready_tau(programs, args.policies, args.slots, thresholds,
                                             args.ready_tau).items():
                    taus[policy].append(tau)
            alone = [sum(c[0] + c[1] for c in p["calls"]) for p in programs]
            for policy in args.policies:
                finish = simulate(programs, policy, args.slots, thresholds,
                                  predict_s=args.predict_s)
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
            if args.ready_tau:
                row["ready_tau"] = statistics.fmean(taus[policy]) if taus[policy] else None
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
    parser.add_argument("--mix", nargs="+", default=[], metavar="SUBSET=SHARE",
                        help="draw each trial's programs in these shares, such as the full "
                             "dataset's: search=5968 interactive_agent=278880 "
                             "tool_calling=707052 (default: at random from the pool)")
    parser.add_argument("--ready-tau", type=int, default=0, metavar="N",
                        help="also score each policy's ranking of the waiting programs "
                             "(Kendall's tau-b) at every Nth choice; 0 skips it")
    parser.add_argument("--split", choices=["train", "validation", "test"])
    parser.add_argument("--subsets", nargs="+")
    parser.add_argument("--only", metavar="FILE",
                        help="use only the programs whose ids are in this file, one per line")
    parser.add_argument("--prefill-tps", type=float, default=5000.0)
    parser.add_argument("--decode-tps", type=float, default=50.0)
    parser.add_argument("--prefix-cache", action="store_true",
                        help="charge prefill only for context added since the program's previous call")
    parser.add_argument("--tool-median-s", type=float, default=1.0)
    parser.add_argument("--tool-sigma", type=float, default=1.0)
    parser.add_argument("--user-think-s", type=float, default=0.0)
    parser.add_argument("--ssjf-noise-sigma", type=float, default=1.0,
                        help="sigma of the lognormal error on ssjf-noisy predictions")
    parser.add_argument("--versus", nargs="+", metavar="POLICY",
                        help="report each policy's paired difference in mean response "
                             "time from these policies (default: fcfs)")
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
    args.mix = parse_mix(args.mix)
    if args.ready_tau < 0:
        raise SystemExit("--ready-tau: needs 0 or more")
    pool, skipped = load_programs(args.processed, split=args.split, subsets=args.subsets)
    if args.only:
        ids = set(Path(args.only).read_text().split())
        pool = [program for program in pool if program["program_id"] in ids]
    if not pool:
        raise SystemExit("no complete programs matched")
    for program in pool:
        program["calls"] = apply_timing(
            program, prefill_tps=args.prefill_tps, decode_tps=args.decode_tps,
            tool_median_s=args.tool_median_s, tool_sigma=args.tool_sigma,
            user_think_s=args.user_think_s, ssjf_noise_sigma=args.ssjf_noise_sigma,
            seed=args.seed, predictions=predictions, prefix_cache=args.prefix_cache)
    results = run_experiment(pool, args)

    print(f"{len(pool)} complete programs available ({skipped} skipped for missing token counts); "
          f"{min(args.programs, len(pool))} per trial, {args.trials} trials, {args.slots} slots")
    print("Simulation estimates under assumed timing; see --help.\n")
    print(f"{'load':>6} {'policy':>16} {'mean resp s':>12} {'p95 resp s':>11} "
          f"{'p95 slowdown':>13}" + (f" {'ready tau':>9}" if args.ready_tau else "")
          + "".join(f" {'vs ' + other + ' s (95% CI)':>28}" for other in args.versus))
    for row in results:
        tau = ""
        if args.ready_tau:
            tau = f" {'-' if row['ready_tau'] is None else format(row['ready_tau'], '.3f'):>9}"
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
              f"{row['p95_response_s']:>11.1f} {row['p95_slowdown']:>13.1f}{tau}{versus}")
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(
            {"settings": vars(args), "programs_available": len(pool), "results": results}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
