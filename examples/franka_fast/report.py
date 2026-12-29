"""Report only complete training and evaluation cells, keeping missing data explicit."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from policy_score import exhausted
from study import EVAL_START, GRID, TIMING_GRID, initialization


def read(path):
    return json.loads(path.read_text())


def human_scores(path, task=None):
    # The same windows must be present on both sides of every paired comparison.
    episodes = {}
    for row in read(path):
        if task is None or row["task"] == task:
            key = (row.get("shard"), row["episode"], row["prompt"])
            episodes.setdefault(key, []).extend(row["nll"])
    if any(len(v) != 16 or not np.isfinite(v).all() for v in episodes.values()):
        raise ValueError(f"Incomplete human probes in {path}")
    return episodes


def paired(before, after):
    if before.keys() != after.keys():
        raise ValueError("Human episodes do not match")
    if not after:
        return (0, None, None, None)
    pre, post = [np.mean(list(scores.values())) for scores in (before, after)]
    return len(after), float(pre), float(post), float(post - pre)


def collect(root, run):
    trained = root / "runs" / run.name
    evaluated = root / "rollouts" / run.name
    if not (trained / "complete").exists():
        return
    manifest = read(trained / "manifest.json")
    if (
        manifest["run"] != run.name
        or manifest.get("initialization", "pi0_fast_base") != initialization(root)
        or set(manifest["seeds"]) != set(run.tasks)
        or any(
            len(set(seeds)) != run.budget or max(seeds) >= EVAL_START
            for seeds in manifest["seeds"].values()
        )
    ):
        raise ValueError(f"Inconsistent training manifest for {run.name}")
    toy = paired(human_scores(trained / "before.json"), human_scores(trained / "after.json"))
    if toy[0] != 31:
        raise ValueError("Need all 31 DROID Toys episodes")
    done = (evaluated / "complete").exists()
    for task in run.tasks:
        row = dict(
            initialization=initialization(root),
            method=run.method,
            budget=run.budget,
            training=run.task,
            task=task,
            steps=manifest["steps"],
            toys_before=toy[1],
            toys_after=toy[2],
            toys_delta=toy[3],
        )
        if done:
            trials = read(evaluated / f"{task}.json")
            if (
                len(trials) != 20
                or sorted(t["seed"] for t in trials) != list(range(EVAL_START, EVAL_START + 20))
                or any(t["task"] != task for t in trials)
            ):
                raise ValueError(f"Incomplete rollout record for {run.name}")
            n, pre, post, delta = paired(
                human_scores(root / "rollouts/base/task-human.json", task),
                human_scores(evaluated / "task-human.json", task),
            )
            wins = sum(t["success"] for t in trials)
            retries = [event for t in trials for event in t["decode_retries"]]
            row.update(
                retried_chunks=len(retries),
                resamples=sum(event["resamples"] for event in retries),
                recovered_chunks=sum(event["recovered"] for event in retries),
                exhausted=sum(exhausted(t) for t in trials),
                human_episodes=n,
                human_before=pre,
                human_after=post,
                human_delta=delta,
                wins=wins,
                trials=len(trials),
                success=wins / len(trials),
                goal=sum(t["reached"] for t in trials) / len(trials),
            )
        yield row


def report(root, partial, grid=GRID):
    expected = sum(len(r.tasks) for r in grid)
    rows = [r for run in grid for r in collect(root, run)]
    done = [r for r in rows if "success" in r]
    print(f"{len(rows)}/{expected} trained task cells, {len(done)}/{expected} evaluated")
    if len(done) != expected and not partial:
        raise ValueError("Missing evaluations. Use --partial for an interim report.")
    if not rows:
        return
    with (root / "policy.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    with (root / "pooled.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "initialization",
                "method",
                "budget",
                "training",
                "wins",
                "trials",
                "success",
                "goal",
                "toys_delta",
                "human_before",
                "human_after",
                "retried_chunks",
                "recovered_chunks",
                "exhausted",
            ]
        )
        groups = {}
        for row in done:
            scope = "all" if row["training"] == "all" else "single"
            groups.setdefault((row["method"], row["budget"], scope), []).append(row)
        for key, group in sorted(groups.items()):
            if len(group) == 5:
                wins = sum(r["wins"] for r in group)
                w.writerow(
                    [
                        initialization(root),
                        *key,
                        wins,
                        100,
                        wins / 100,
                        np.mean([r["goal"] for r in group]),
                        np.mean([r["toys_delta"] for r in group]),
                        *[
                            np.mean([r[k] for r in group])
                            if all(r[k] is not None for r in group)
                            else None
                            for k in ("human_before", "human_after")
                        ],
                        *[
                            sum(r[k] for r in group)
                            for k in ("retried_chunks", "recovered_chunks", "exhausted")
                        ],
                    ]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--timing-pairs", action="store_true")
    args = parser.parse_args()
    report(args.root, args.partial, TIMING_GRID if args.timing_pairs else GRID)
