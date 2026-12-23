"""Paired comparisons on matched simulation seeds and human episodes."""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np
from report import human_scores, read, report
from study import BUDGETS, EVAL_START, GRID, METHODS, PROMPTS, Run, initialization

SCOPES = ("single", "all")


def outcomes(folder, task):
    trials = read(folder / f"{task}.json")
    if sorted(t["seed"] for t in trials) != list(range(EVAL_START, EVAL_START + 20)):
        raise ValueError(f"Unexpected evaluation seeds in {folder} for {task}")
    scores = human_scores(folder / "task-human.json", task)
    return {
        "success": {trial["seed"]: int(trial["success"]) for trial in trials},
        "human_after": {key: np.mean(values) for key, values in scores.items()},
    }


def check_splits(base, droid):
    for run in GRID:
        path = Path("runs") / run.name / "manifest.json"
        first, second = read(base / path), read(droid / path)
        for field in ("seeds", "seed", "steps", "batch"):
            if first[field] != second[field]:
                raise ValueError(f"{run.name} differs in {field}")
        longest = Run(max(BUDGETS), "all", run.method)
        full = read(base / "runs" / longest.name / "manifest.json")
        for task in run.tasks:
            if first["seeds"][task] != full["seeds"][task][: run.budget]:
                raise ValueError(f"Non-nested data for {run.name}, {task}")


def bootstrap(groups, draws=10000):
    """Resample pairs within each fixed task. Reuse each draw across training settings."""
    rng = np.random.default_rng(42)
    estimates, samples = [], []
    for pairs in groups:
        keys = sorted(pairs[0][0])
        if not keys or any(sorted(side) != keys for pair in pairs for side in pair):
            raise ValueError("Unmatched or empty evaluation sets")
        delta = np.mean([[a[k] - b[k] for k in keys] for a, b in pairs], axis=0)
        estimates.append(delta.mean())
        samples.append(rng.choice(delta, (draws, len(delta))).mean(axis=1))
    bounds = np.quantile(np.mean(samples, axis=0), [0.025, 0.975])
    return np.mean(estimates), *bounds


def comparisons(base, droid):
    results = {}
    for root in (base, droid):
        init = initialization(root)
        for task in PROMPTS:
            reference = outcomes(root / "rollouts/base", task)
            for scope, budget in product(SCOPES, BUDGETS):
                results[init, "untuned", scope, budget, task] = reference
        for run in GRID:
            for task in run.tasks:
                scope = "all" if run.task == "all" else "single"
                key = init, run.method, scope, run.budget, task
                results[key] = outcomes(root / "rollouts" / run.name, task)

    start, end = initialization(base), initialization(droid)
    contrasts = [
        ((init, "datafarm"), (init, other))
        for init in (start, end)
        for other in ("ocbench", "tamp")
    ]
    contrasts.extend(((end, method), (start, method)) for method in METHODS)
    contrasts.extend(
        ((init, method), (init, "untuned")) for init, method in product((start, end), METHODS)
    )
    for left, right in contrasts:
        for scope, budget in [*product(SCOPES, BUDGETS), ("both", "all")]:
            settings = list(product(SCOPES, BUDGETS)) if scope == "both" else [(scope, budget)]
            for metric in ("success", "human_after"):
                groups = [
                    [
                        (results[*left, s, b, task][metric], results[*right, s, b, task][metric])
                        for s, b in settings
                    ]
                    for task in PROMPTS
                ]
                yield *left, *right, scope, budget, metric, *bootstrap(groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("work/policies"))
    p.add_argument("--droid", type=Path, default=Path("work/policies-droid"))
    args = p.parse_args()
    if (initialization(args.root), initialization(args.droid)) != (
        "pi0_fast_base",
        "pi0_fast_droid",
    ):
        raise ValueError("Supply base then DROID")
    for directory in (args.root, args.droid):
        report(directory, partial=False)
    check_splits(args.root, args.droid)
    rows = list(comparisons(args.root, args.droid))
    with (args.root / "paired.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            "init_a method_a init_b method_b training budget metric a_minus_b lo95 hi95".split()
        )
        writer.writerows(rows)
