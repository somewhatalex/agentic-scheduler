#!/usr/bin/env python3
"""How well do the steps a task has done tell how many steps it has left?

For each data type, this reports Spearman's rank correlation between steps done
and steps left (this step included), over the moments before every step of every
complete task. A positive number means tasks that got far have more left, so
ranking by work already done (Agentix) can work. A number near 0 means work done
says little. A negative number means tasks that got far are nearly finished.

    python scripts/analyze_progress.py data/processed/slice-30k-v2 progress.json
"""

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def progress(examples, smallest=1):
    """Turn (type, steps done, steps left) examples into {type: summary}.

    Averages by steps done leave out groups with fewer than `smallest` examples.
    The correlation is None if steps done or steps left never varies."""
    from scipy.stats import spearmanr

    by_type = defaultdict(list)
    for name, done, left in examples:
        by_type[name].append((done, left))
    summary = {}
    for name, pairs in sorted(by_type.items()):
        groups = defaultdict(list)
        for done, left in pairs:
            groups[done].append(left)
        varies = len({d for d, _ in pairs}) > 1 and len({n for _, n in pairs}) > 1
        correlation = float(spearmanr(*zip(*pairs)).statistic) if varies else math.nan
        summary[name] = {
            "examples": len(pairs),
            "spearman": None if math.isnan(correlation) else correlation,
            "by_steps_done": [
                {"steps_done": done, "examples": len(left),
                 "mean_steps_left": statistics.fmean(left)}
                for done, left in sorted(groups.items()) if len(left) >= smallest],
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("processed", help="schema-version-2 ingestion output directory")
    parser.add_argument("output", help="new JSON file")
    parser.add_argument("--smallest", type=int, default=100,
                        help="leave out averages over fewer examples than this")
    args = parser.parse_args()
    if Path(args.output).exists():
        raise SystemExit(f"{args.output} already exists")

    import pyarrow.parquet as pq

    rows = pq.read_table(Path(args.processed) / "examples.parquet", columns=[
        "subset", "program_step_index", "y_program_remaining_assistant_turns"]).to_pylist()
    summary = progress([(r["subset"], r["program_step_index"],
                         r["y_program_remaining_assistant_turns"]) for r in rows
                        if r["y_program_remaining_assistant_turns"] is not None], args.smallest)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(
        {"settings": vars(args), "types": summary}, indent=2))
    for name, result in summary.items():
        correlation = "-" if result["spearman"] is None else format(result["spearman"], "+.2f")
        print(f"{name:>18}  {result['examples']:>7} examples  Spearman {correlation}")


if __name__ == "__main__":
    main()
