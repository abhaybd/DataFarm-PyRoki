"""Relate frozen-policy NLL and DATAFARM scores to observed LoRA-64 success."""

import argparse
import csv
import json
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np
from action_nll import MICROWAVE, SETS
from paired import mean_interval
from scipy.stats import rankdata
from study import HORIZON, OBS_STRIDE

OUT = Path("docs/results/franka_nll")
PREVIOUS = Path("docs/results/franka_retention")
METRICS = (
    "token",
    "chunk",
    "sequence",
    "training_loss",
    "unpad_token",
    "unpad_chunk",
    "tokens",
    "motion",
    "posture",
)
TASKS = ("source", "pooled", "bowl", "tabletop")
SCOPES = ("all", "shared", "same_rig")


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def read_episodes(path):
    rows = read(path)
    for r in rows:
        for k in ("seed", "index", "windows"):
            r[k] = int(r[k])
        for k in METRICS:
            r[k] = float(r[k])
    return rows


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def episode(group):
    steps = int(group[0]["steps"])
    if [int(r["t"]) for r in group] != list(range(0, steps, OBS_STRIDE)) or any(
        int(r["steps"]) != steps or (r["padded"] == "True") != (int(r["t"]) + HORIZON > steps)
        for r in group
    ):
        raise ValueError("Incomplete observation grid")
    full = np.array([r["padded"] == "False" for r in group])
    tok, ns, action, suffix, sequence = np.array(
        [
            [float(r[k]) for r in group]
            for k in ("tokens", "suffix_tokens", "action_nll", "suffix_nll", "sequence_nll")
        ]
    )
    if (
        not full.any()
        or (tok <= 0).any()
        or (tok >= ns).any()
        or not np.all((0 <= action) & (action <= sequence + 1e-3) & (sequence <= suffix + 1e-3))
    ):
        raise ValueError("Invalid FAST reductions")
    return dict(
        windows=len(group),
        token=np.mean(action / tok),
        chunk=action.mean(),
        sequence=sequence.mean(),
        training_loss=np.mean(suffix / ns),
        unpad_token=np.mean((action / tok)[full]),
        unpad_chunk=action[full].mean(),
        tokens=tok.mean(),
    )


def style_scores(work):
    """Score all 50 training demonstrations for each fit, including the four replacements."""
    from style_rank import MAXLEN, measured, scorer, windows

    from datafarm_pyroki import load_encoder, load_joint_prior

    fn = scorer(load_encoder(), load_joint_prior())
    data = {}
    for cohort, task, method in SETS:
        if cohort == "constant":
            path = work / "retention/remote-replay" / task
            manifest = (
                work
                / "retention/constant/runs"
                / f"droid-{method}-{task}-50-lora64"
                / "manifest.json"
            )
            seeds = json.loads(manifest.read_text())["seeds"][task]
        else:
            path = work / "original/selected" / task
            seeds = json.loads((path / "seeds.json").read_text())
        samples = []
        for seed in seeds:
            q = measured(path / str(seed) / method, True)
            samples.extend(x for _, _, _, x in windows(task, seed, {method: q}))
        vals = []
        for start in range(0, len(samples), 100):
            batch = samples[start : start + 100]
            x = np.stack([np.pad(q, ((0, MAXLEN - len(q)), (0, 0))) for q in batch])
            vals.append(np.asarray(fn(x, np.array([len(q) for q in batch]))))
        means = np.concatenate(vals).reshape(50, -1, 2).mean(axis=1, dtype=float)
        for i, (seed, (motion, posture)) in enumerate(zip(seeds, means, strict=True)):
            data[cohort, task, method, i] = (seed, motion, posture)
    return data


def load_episodes(root, work):
    style = style_scores(work)
    rows = []
    for cohort, task, method in SETS:
        groups = defaultdict(list)
        for r in read(root / f"{cohort}-{task}-{method}.csv"):
            groups[int(r["index"])].append(r)
        if set(groups) != set(range(50)):
            raise ValueError("Missing training episodes")
        for i, group in sorted(groups.items()):
            seed, motion, posture = style[cohort, task, method, i]
            rig = "left" if i % 2 else "right"
            if any(int(x["seed"]) != seed or x["rig"] != rig for x in group):
                raise ValueError("Motion and NLL scene mismatch")
            rows.append(
                dict(
                    cohort=cohort,
                    task=task,
                    method=method,
                    index=i,
                    seed=seed,
                    rig=rig,
                    **episode(group),
                    motion=motion,
                    posture=posture,
                )
            )
    return rows


def outcomes():
    rates = {}
    for r in read(PREVIOUS / "original/runs.csv"):
        if r["source"] != "untuned":
            rates[
                "original",
                r["source"],
                r["method"],
                int(r["training_seed"]),
                int(r["step"]),
                r["task"],
            ] = float(r["rate"])
    for r in read(PREVIOUS / "regularization/summary.csv"):
        if r["rank"] == "64" and r["kind"] == "lora":
            rates["constant", MICROWAVE, r["method"], 42, int(r["step"]), r["task"]] = float(
                r["rate"]
            )
    return rates


def summary(rows):
    rates = outcomes()
    common = set.intersection(
        *[
            {(r["seed"], r["rig"]) for r in rows if (r["cohort"], r["task"], r["method"]) == key}
            for key in SETS
            if key[1] == MICROWAVE
        ]
    )
    shared = set.intersection(
        *[
            {r["seed"] for r in rows if (r["cohort"], r["task"], r["method"]) == key}
            for key in SETS
            if key[1] == MICROWAVE
        ]
    )
    results = []
    for cohort, task, method in SETS:
        data = [r for r in rows if (r["cohort"], r["task"], r["method"]) == (cohort, task, method)]
        for scope in SCOPES if task == MICROWAVE else ["all"]:
            demos = [
                r
                for r in data
                if scope == "all"
                or (scope == "shared" and r["seed"] in shared)
                or (scope == "same_rig" and (r["seed"], r["rig"]) in common)
            ]
            values = {}
            for k in METRICS:
                values[k], values[k + "_lo"], values[k + "_hi"] = mean_interval(
                    [[r[k] for r in demos]]
                )
            for step in (750, 3000):
                for seed in (42, 43) if cohort == "original" else (42,):
                    outcomes_row = {
                        t: rates[cohort, task, method, seed, step, task if t == "source" else t]
                        for t in TASKS
                    }
                    results.append(
                        dict(
                            cohort=cohort,
                            task=task,
                            method=method,
                            scope=scope,
                            step=step,
                            training_seed=seed,
                            demos=len(demos),
                            **outcomes_row,
                            transfer_delta=outcomes_row["pooled"] - 0.68,
                            **values,
                        )
                    )
    return results


def assess(cost, source, transfer):
    """Lower surprise should predict larger improvements on BOTH axes."""
    x = rankdata(-np.asarray(cost))
    x = (x - x.mean()) / np.linalg.norm(x - x.mean())
    null = np.asarray(list(permutations(x)))
    stats = {}
    for name, y in [("source", source), ("transfer", transfer)]:
        z = rankdata(y)
        z = (z - z.mean()) / np.linalg.norm(z - z.mean())
        stats[name + "_rho"] = x @ z
        stats[name + "_p"] = np.mean(np.abs(null @ z) >= abs(x @ z) - 1e-10)
    i, j = np.where((source[:, None] > source) & (transfer[:, None] > transfer))
    return dict(**stats, better_both=len(i), correct=int(np.sum(x[i] > x[j])))


def associations(results):
    rows = []
    for step in (750, 3000):
        for cohort in ("original", "constant"):
            for scope in SCOPES:
                samples = [
                    r
                    for r in results
                    if r["task"] == MICROWAVE
                    and r["scope"] == scope
                    and r["step"] == step
                    and r["training_seed"] == 42
                    and (r["method"] != "datafarm" or r["cohort"] == cohort)
                ]
                if len(samples) != 5 or len({r["method"] for r in samples}) != 5:
                    raise ValueError("Expected exactly five generators")
                for k in METRICS:
                    x, source, transfer = np.array(
                        [[r[m] for r in samples] for m in (k, "source", "pooled")]
                    )
                    rows.append(
                        dict(
                            step=step,
                            jax_set=cohort,
                            scope=scope,
                            metric=k,
                            **assess(x, source, transfer),
                        )
                    )
    return rows


def evaluation_intervals(results, draws=10000, metrics=METRICS):
    """Hold the five datasets and policies fixed, resample evaluation scenes within task."""
    trials = defaultdict(dict)
    for cohort, folder in [("original", "original"), ("constant", "regularization")]:
        for r in read(PREVIOUS / folder / "trials.csv"):
            if cohort == "original":
                if r["source"] != MICROWAVE or r["training_seed"] != "42":
                    continue
            elif r["kind"] != "lora" or r["rank"] != "64" or r["method"] == "datafarm":
                continue
            key = int(r["step"]), r["task"], r["method"]
            trials[key][int(r["seed"]), r["rig"]] = int(r["completed"] == "True")

    def unit_ranks(a):
        ranks = rankdata(a, axis=-1)
        ranks -= ranks.mean(axis=-1, keepdims=True)
        norm = np.linalg.norm(ranks, axis=-1, keepdims=True)
        return ranks / np.where(norm > 0, norm, np.nan)

    intervals = []
    for step in (750, 3000):
        data = [
            r
            for r in results
            if r["task"] == MICROWAVE
            and r["scope"] == "all"
            and r["step"] == step
            and r["training_seed"] == 42
            and (r["method"] != "datafarm" or r["cohort"] == "original")
        ]
        rng = np.random.default_rng(42)
        samples = {}
        for task in (MICROWAVE, "bowl", "tabletop"):
            groups = [trials[step, task, r["method"]] for r in data]
            if len(groups[0]) != 100 or any(g.keys() != groups[0].keys() for g in groups):
                raise ValueError("Unmatched evaluation scenes")
            wins = np.array([[g[k] for g in groups] for k in sorted(groups[0])])
            counts = rng.multinomial(100, np.full(100, 0.01), size=draws)
            outcome = "source" if task == MICROWAVE else task
            np.testing.assert_allclose(wins.mean(axis=0), [r[outcome] for r in data])
            samples[outcome] = np.vstack((wins.sum(axis=0), counts @ wins))
        samples["pooled"] = samples["bowl"] + samples["tabletop"]
        for outcome, wins in samples.items():
            y = unit_ranks(wins)
            scores = {m: y @ unit_ranks(-np.array([r[m] for r in data])) for m in metrics}
            for m, s in scores.items():
                lo, hi = np.nanquantile(s[1:], (0.025, 0.975))
                delta = scores["token"] - s
                dlo, dhi = np.nanquantile(delta[1:], (0.025, 0.975))
                intervals.append(
                    dict(
                        step=step,
                        outcome=outcome,
                        metric=m,
                        rho=s[0],
                        lo=lo,
                        hi=hi,
                        token_minus_metric=delta[0],
                        delta_lo=dlo,
                        delta_hi=dhi,
                    )
                )
    return intervals


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("work/original/action-nll"))
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--from-episodes", type=Path, help="Reuse saved per-demo scores")
    args = p.parse_args()
    rows = (
        read_episodes(args.from_episodes)
        if args.from_episodes
        else load_episodes(args.root, args.work)
    )
    results = summary(rows)
    args.out.mkdir(exist_ok=True, parents=True)
    if not args.from_episodes:
        write(args.out / "episodes.csv", rows)
    write(args.out / "results.csv", results)
    write(args.out / "associations.csv", associations(results))
    write(args.out / "evaluation_intervals.csv", evaluation_intervals(results))
    print(len(rows), "episodes", sum(r["windows"] for r in rows), "observation windows")
