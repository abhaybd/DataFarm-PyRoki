"""Link disposable LoRA loss changes to the corresponding closed-loop rollouts."""

import argparse
import json
from pathlib import Path

import numpy as np
from action_nll import MICROWAVE, SETS
from action_nll_report import OUT as NLL
from action_nll_report import assess, evaluation_intervals, read, write
from paired import mean_interval
from scipy.stats import rankdata
from virtual_update import RUNS, STEPS

OUT = Path("docs/results/franka_virtual")
METRICS = (
    "token",
    "motion",
    "posture",
    "grad_norm",
    "displacement",
    "neg_cosine_toys",
    "neg_cosine_droid",
    "first_toys",
    "linear_toys",
    "linear_droid",
    "synthetic",
    "toys",
    "droid",
    "droid_bowl",
    "combined",
)


def changes(before, after):
    if before.keys() != after.keys():
        raise ValueError("Probe episodes differ across steps")
    return {k: after[k] - v for k, v in before.items()}


def measure(result, step):
    """All rank predictors use lower-is-better costs. Keep the raw signed loss changes."""
    base = result["probes"]["0"]
    after = result["probes"][str(step)]
    update = result["updates"][str(step)]
    stats = dict(
        grad_norm=result["norms"]["synthetic"],
        displacement=update["norm"],
        neg_cosine_toys=-result["cosine"]["toys"],
        neg_cosine_droid=-result["cosine"]["droid"],
        first_toys=result["updates"]["1"]["toys"],
        linear_toys=update["toys"],
        linear_droid=update["droid"],
        linear_synthetic=update["synthetic"],
    )
    for name, n in [("toys", 31), ("droid", 97), ("synthetic", 50)]:
        delta = changes(base[name], after[name])
        if len(delta) != n:
            raise ValueError("Incomplete probe")
        stats[name + "_initial"] = np.mean(list(base[name].values()))
        stats[name], stats[name + "_lo"], stats[name + "_hi"] = mean_interval(
            [list(delta.values())]
        )
        if name == "droid":
            for task in ("bowl", "block", "open_microwave", "open_drawer", "mug"):
                subset = [v for k, v in delta.items() if k.startswith(task + "-")]
                stats["droid_" + task] = np.mean(subset)
    if not np.isfinite(list(stats.values())).all():
        raise ValueError("Nonfinite replay metrics")
    return stats


def summarize(root):
    outcomes = read(NLL / "results.csv")
    rows = []
    reference = {}
    for i, (idx, seed) in enumerate(RUNS):
        result = json.loads((root / f"run-{i:02}.json").read_text())
        cohort, task, method = SETS[idx]
        info = dict(index=i, cohort=cohort, task=task, method=method, seed=seed)
        if any(result[k] != v for k, v in info.items()):
            raise ValueError("Mismatched virtual run")
        checks = np.array([result["checks"][str(s)] for s in (1, 2, 3, 50, 100)])
        errors = abs(checks[:, 0] - checks[:, 1])
        for name, values in result["probes"]["0"].items():
            which = (name, idx if name == "synthetic" else None)
            first = reference.setdefault(which, values)
            if values.keys() != first.keys():
                raise ValueError("Unmatched reference data")
            np.testing.assert_allclose([values[k] for k in first], list(first.values()), atol=0.005)
        matched = [
            r
            for r in outcomes
            if (r["cohort"], r["task"], r["method"]) == SETS[idx]
            and r["scope"] == "all"
            and int(r["training_seed"]) == seed
        ]
        if sorted(int(r["step"]) for r in matched) != [750, 3000]:
            raise ValueError("Missing policy outcome")
        for prefix in STEPS:
            stats = measure(result, prefix)
            for r in matched:
                rows.append(
                    dict(
                        **info,
                        prefix=prefix,
                        step=int(r["step"]),
                        scope="all",
                        training_seed=seed,
                        max_loss_error=errors.max(),
                        **stats,
                        **{
                            k: float(r[k])
                            for k in (
                                "token",
                                "motion",
                                "posture",
                                "source",
                                "pooled",
                                "bowl",
                                "tabletop",
                            )
                        },
                    )
                )
    return rows


def rank_costs(samples):
    """Use equal ranks for the two loss changes, with no fitted weights."""
    costs = {m: np.array([r[m] for r in samples]) for m in METRICS if m != "combined"}
    costs["combined"] = (rankdata(costs["toys"]) + rankdata(costs["synthetic"])) / 2
    return costs


def paired_probes(root):
    """Contrast human loss changes within episodes, averaging matched training seeds first."""
    data = {}
    for i, (idx, seed) in enumerate(RUNS):
        data[idx, seed] = json.loads((root / f"run-{i:02}.json").read_text())["probes"]
    rows = []
    for a, b in [(0, 3), (3, 4), (1, 0), (2, 0), (7, 6)]:
        seeds = [s for s in (42, 43) if (a, s) in data and (b, s) in data]
        for step in STEPS:
            for probe in ("toys", "droid"):
                paired = []
                for seed in seeds:
                    left, right = data[a, seed], data[b, seed]
                    x, y = [changes(p["0"][probe], p[str(step)][probe]) for p in (left, right)]
                    diff = changes(y, x)
                    paired.append([diff[k] for k in sorted(diff)])
                mu, lo, hi = mean_interval([np.mean(paired, axis=0)])
                rows.append(
                    dict(
                        task=SETS[a][1],
                        method=SETS[a][2],
                        reference=SETS[b][2],
                        seeds=len(seeds),
                        prefix=step,
                        probe=probe,
                        delta=mu,
                        lo=lo,
                        hi=hi,
                    )
                )
    return rows


def compare(rows):
    scores, intervals = [], []
    for prefix in STEPS:
        group = [r.copy() for r in rows if r["prefix"] == prefix]
        for step in (750, 3000):
            for cohort in ("original", "constant"):
                samples = [
                    r
                    for r in group
                    if r["step"] == step
                    and r["task"] == MICROWAVE
                    and r["seed"] == 42
                    and (r["method"] != "datafarm" or r["cohort"] == cohort)
                ]
                if len(samples) != 5:
                    raise ValueError("Missing microwave baselines")
                cost = rank_costs(samples)
                if cohort == "original":
                    for r, value in zip(samples, cost["combined"], strict=True):
                        r["combined"] = value
                source, transfer = np.array([[r[k] for r in samples] for k in ("source", "pooled")])
                i, j = np.where((source[:, None] > source) & (transfer[:, None] > transfer))
                for metric, x in cost.items():
                    stats = assess(x, source, transfer)
                    scores.append(
                        dict(
                            prefix=prefix,
                            step=step,
                            jax_set=cohort,
                            metric=metric,
                            **stats,
                            ties=int(np.sum(x[i] == x[j])),
                        )
                    )
        intervals.extend(
            dict(prefix=prefix, **r) for r in evaluation_intervals(group, metrics=METRICS)
        )
    return scores, intervals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT / "raw")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    rows = summarize(args.root)
    scores, intervals = compare(rows)
    args.out.mkdir(exist_ok=True, parents=True)
    write(args.out / "results.csv", rows)
    write(args.out / "associations.csv", scores)
    write(args.out / "intervals.csv", intervals)
    write(args.out / "paired.csv", paired_probes(args.root))
    print(
        "Largest absolute difference from archived training loss",
        max(r["max_loss_error"] for r in rows),
    )
