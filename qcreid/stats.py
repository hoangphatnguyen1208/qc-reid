"""Paired query-level statistics for QC evaluation files."""

import argparse
import json
import random
from pathlib import Path
from statistics import fmean, quantiles, stdev


def load(path, minimum):
    data = json.loads(path.read_bytes())
    rows = data.get("per_query")
    if not rows:
        raise ValueError(f"{path}: per_query is missing or empty; rerun qc_rerank.py")
    n = data["n"]
    if n < 1 or any(len(column) != n for column in rows.values()):
        raise ValueError(f"{path}: inconsistent or empty query columns")
    if minimum and "ngroups" not in rows:
        raise ValueError(f"{path}: fallback requires per_query.ngroups")
    scores = {}
    for mode in ("base", "qc", "fuse"):
        scores[mode] = []
        for metric in ("r1", "ap"):
            col = rows[f"{mode}_{metric}"]
            if minimum and mode != "base":
                base = rows[f"base_{metric}"]
                col = [b if g < minimum else v for b, v, g in zip(base, col, rows["ngroups"])]
            scores[mode].append(col)
    return data["dataset"], n, scores


def ci(runs, n):
    scores = runs[0]
    comparisons = [(mode + " - base", scores[mode], scores["base"]) for mode in ("qc", "fuse")]
    if len(runs) == 2:
        comparisons = [("qc - other qc", scores["qc"], runs[1]["qc"])]
    for label, current, reference in comparisons:
        for metric, a, b in zip(("Rank-1", "mAP"), current, reference):
            delta = [100 * (x - y) for x, y in zip(a, b)]
            rng = random.Random(0)  # Reuse the same paired draws for each metric.
            draws = [fmean(rng.choices(delta, k=n)) for _ in range(1000)]
            cuts = quantiles(draws, n=400, method="inclusive")
            print(f"{label}, {metric}: {fmean(delta):+.2f} pp (95% CI [{cuts[9]:+.2f}, {cuts[389]:+.2f}])")


def heldout(runs, n):
    if n < 2:
        raise ValueError("heldout requires at least two queries")
    candidates = []
    for scores in runs:
        for mode in ("qc", "fuse"):
            r1, ap = scores[mode]
            objective = [x + y for x, y in zip(r1, ap)]
            gains = [[100 * (x - y) for x, y in zip(col, base)]
                     for col, base in zip(scores[mode], scores["base"])]
            candidates.append((objective, gains))
    rng = random.Random(0)
    indices = list(range(n))
    trials = [[], []]
    for _ in range(200):
        rng.shuffle(indices)
        train, test = indices[:n // 2], indices[n // 2:]
        _, gains = max(candidates, key=lambda item: fmean(item[0][i] for i in train))
        for trial, gain in zip(trials, gains):
            trial.append(fmean(gain[i] for i in test))
    for metric, trial in zip(("Rank-1", "mAP"), trials):
        print(f"{metric} gain: mean {fmean(trial):+.2f} pp, SD {stdev(trial):.2f} pp")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    interval = commands.add_parser("ci", help="paired bootstrap confidence intervals")
    interval.add_argument("run", type=Path)
    interval.add_argument("--vs", type=Path)
    split = commands.add_parser("heldout", help="select and evaluate on disjoint halves")
    split.add_argument("runs", nargs="+", type=Path)
    for cmd in (interval, split):
        cmd.add_argument("--min-groups", type=int, default=0)
    args = parser.parse_args()
    paths = args.runs if args.command == "heldout" else [args.run] + ([args.vs] if args.vs else [])
    try:
        data = [load(path, args.min_groups) for path in paths]
        if len({(dataset, n) for dataset, n, _ in data}) != 1:
            raise ValueError("aligned runs must have the same dataset and query count")
        compute = ci if args.command == "ci" else heldout
        compute([scores for _, _, scores in data], data[0][1])
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
