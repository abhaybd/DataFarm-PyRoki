"""Paired comparisons on matched simulation seeds and human episodes."""

import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import NormalDist

import numpy as np
from policy_score import exhausted
from report import human_scores, read, report
from study import (
    BUDGETS,
    EVAL_START,
    GRID,
    METHODS,
    PROMPTS,
    TIMING_GRID,
    TIMING_METHODS,
    Run,
    initialization,
)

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


def check_splits(base, droid, grid=GRID):
    for run in grid:
        path = Path("runs") / run.name / "manifest.json"
        first, second = read(base / path), read(droid / path)
        for field in ("seeds", "seed", "steps", "batch"):
            if first[field] != second[field]:
                raise ValueError(f"{run.name} differs in {field}")
        if run.method == "datafarm_tiptop":
            counterpart = Run(run.budget, run.task, "datafarm")
            timed = read(base / "runs" / counterpart.name / "manifest.json")
            if any(first[k] != timed[k] for k in ("seeds", "seed", "steps", "batch")):
                raise ValueError(f"Unmatched timing data for {run.name}")
        longest = Run(max(BUDGETS), "all", run.method)
        full = read(base / "runs" / longest.name / "manifest.json")
        for task in run.tasks:
            if first["seeds"][task] != full["seeds"][task][: run.budget]:
                raise ValueError(f"Non-nested data for {run.name}, {task}")


def mean_interval(groups, draws=10000):
    """Bootstrap independent observations within each equally weighted task."""
    rng = np.random.default_rng(42)
    estimates, samples = [], []
    for values in groups:
        values = np.asarray(values, dtype=float)
        if not values.size or values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError("Expected finite observations for each task")
        estimates.append(values.mean())
        samples.append(rng.choice(values, (draws, len(values))).mean(axis=1))
    bounds = np.quantile(np.mean(samples, axis=0), [0.025, 0.975])
    return np.mean(estimates), *bounds


def bootstrap(groups, draws=10000):
    """Resample pairs within each fixed task. Reuse each draw across training settings."""
    differences = []
    for pairs in groups:
        keys = sorted(pairs[0][0])
        if not keys or any(sorted(side) != keys for pair in pairs for side in pair):
            raise ValueError("Unmatched or empty evaluation sets")
        delta = np.mean([[a[k] - b[k] for k in keys] for a, b in pairs], axis=0)
        differences.append(delta)
    return mean_interval(differences, draws)


def wilson(wins, n):
    """Wilson score bounds remain informative even at zero or perfect success."""
    z = NormalDist().inv_cdf(0.975)
    p = wins / n
    center = (wins + z**2 / 2) / (n + z**2)
    half = z * np.sqrt(n * p * (1 - p) + z**2 / 4) / (n + z**2)
    return p, max(0, center - half), min(1, center + half)


def shared_probe(scores):
    """Average policies on each common Toys episode before resampling episodes."""
    keys = sorted(scores[0])
    if len(keys) != 31 or any(sorted(s) != keys for s in scores):
        raise ValueError("Mismatched Toys episodes")
    return np.mean([[np.mean(s[k]) for k in keys] for s in scores], axis=0)


def intervals(root, methods=METHODS):
    for method, scope, budget in product(methods, SCOPES, BUDGETS):
        key = initialization(root), method, scope, budget
        groups = {m: [] for m in ("success", "human_after", "goal", "exhausted", "resamples")}
        toys = []
        for task in PROMPTS:
            run = Run(budget, task if scope == "single" else "all", method)
            folder = root / "rollouts" / run.name
            trials = sorted(read(folder / f"{task}.json"), key=lambda t: t["seed"])
            wins = [int(t["success"]) for t in trials]
            scores = human_scores(folder / "task-human.json", task)
            losses = [np.mean(scores[k]) for k in sorted(scores)]
            yield *key, task, "success", "wilson", *wilson(sum(wins), len(wins))
            yield *key, task, "human_after", "bootstrap", *mean_interval([losses])
            groups["success"].append(wins)
            groups["human_after"].append(losses)
            groups["goal"].append([int(t["reached"]) for t in trials])
            groups["exhausted"].append([exhausted(t) for t in trials])
            groups["resamples"].append(
                [sum(e["resamples"] for e in t["decode_retries"]) for t in trials]
            )
            if scope == "single" or not toys:
                toys.append(human_scores(root / "runs" / run.name / "after.json"))
        groups["toys_after"] = [shared_probe(toys)]
        for metric, observations in groups.items():
            yield *key, "pooled", metric, "bootstrap", *mean_interval(observations)


def comparisons(base, droid, grid=GRID, methods=METHODS):
    results = {}
    for root in (base, droid):
        init = initialization(root)
        for task in PROMPTS:
            reference = outcomes(root / "rollouts/base", task)
            for scope, budget in product(SCOPES, BUDGETS):
                results[init, "untuned", scope, budget, task] = reference
        for run in grid:
            for task in run.tasks:
                scope = "all" if run.task == "all" else "single"
                key = init, run.method, scope, run.budget, task
                results[key] = outcomes(root / "rollouts" / run.name, task)

    start, end = initialization(base), initialization(droid)
    contrasts = [
        ((init, "datafarm"), (init, other))
        for init in (start, end)
        for other in methods
        if other != "datafarm"
    ]
    contrasts.extend(((end, method), (start, method)) for method in methods)
    contrasts.extend(
        ((init, method), (init, "untuned")) for init, method in product((start, end), methods)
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


def changes(root, previous):
    """Pair the budget endpoints and the DATAFARM rerun on the same held-out cases."""
    init = initialization(root)
    if init != initialization(previous) or root.samefile(previous):
        raise ValueError("Expected a separate archive with the same initialization")

    def contrast(scope, method, budget_a, reference, budget_b):
        method_b = method if reference == root else "datafarm_previous"
        groups = {metric: [] for metric in ("success", "human_after")}
        for task in PROMPTS:
            training = task if scope == "single" else "all"
            pair = []
            for folder, budget in ((root, budget_a), (reference, budget_b)):
                run = Run(budget, training, method)
                directory = folder / "rollouts" / run.name
                manifest = read(folder / "runs" / run.name / "manifest.json")
                if (
                    not (directory / "complete").is_file()
                    or manifest.get("initialization", "pi0_fast_base") != init
                    or manifest["run"] != run.name
                    or len(set(manifest["seeds"][task])) != budget
                    or (manifest["seed"], manifest["batch"], manifest["steps"])
                    != (42, 8, 3000 * len(run.tasks))
                ):
                    raise ValueError(f"Inconsistent experiment in {directory}")
                pair.append(outcomes(directory, task))
            for metric in groups:
                groups[metric].append([(pair[0][metric], pair[1][metric])])
        for metric, observations in groups.items():
            yield (
                init,
                scope,
                method,
                budget_a,
                method_b,
                budget_b,
                metric,
                *bootstrap(observations),
            )

    for scope in SCOPES:
        for method in METHODS:
            yield from contrast(scope, method, max(BUDGETS), root, min(BUDGETS))
        for budget in BUDGETS:
            yield from contrast(scope, "datafarm", budget, previous, budget)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("work/policies"))
    p.add_argument("--droid", type=Path, default=Path("work/policies-droid"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--timing-pairs", action="store_true")
    mode.add_argument(
        "--previous",
        nargs=2,
        type=Path,
        metavar=("BASE", "DROID"),
        help="Also compare the DATAFARM rerun against these archived roots",
    )
    args = p.parse_args()
    grid, methods = (TIMING_GRID, TIMING_METHODS) if args.timing_pairs else (GRID, METHODS)
    if (initialization(args.root), initialization(args.droid)) != (
        "pi0_fast_base",
        "pi0_fast_droid",
    ):
        raise ValueError("Supply base then DROID")
    for directory in (args.root, args.droid):
        report(directory, partial=False, grid=grid)
    check_splits(args.root, args.droid, grid)
    for directory in (args.root, args.droid):
        estimates = list(intervals(directory, methods))
        with (directory / "intervals.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                "initialization method training budget task metric "
                "ci_method estimate lo95 hi95".split()
            )
            writer.writerows(estimates)
    rows = list(comparisons(args.root, args.droid, grid, methods))
    with (args.root / "paired.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            "init_a method_a init_b method_b training budget metric a_minus_b lo95 hi95".split()
        )
        writer.writerows(rows)
    if args.previous:
        rows = [
            row
            for root, old in zip((args.root, args.droid), args.previous, strict=True)
            for row in changes(root, old)
        ]
        with (args.root / "changes.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                "initialization training method_a budget_a method_b budget_b metric "
                "a_minus_b lo95 hi95".split()
            )
            writer.writerows(rows)
