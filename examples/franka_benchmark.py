"""Matched MuJoCo episodes for OCBench, PyRoki and DATAFARM on a Franka."""

import argparse
import json
from pathlib import Path

import numpy as np
from _franka_rollout import Episode
from _franka_tasks import TASKS, Task
from _pick_place_scene import fetch_assets

METHODS = ("ocbench", "datafarm", "tamp")


def evaluate(args):
    assets = fetch_assets(args.asset_cache)
    planners = {}
    for task_name in args.tasks:
        for seed in range(args.start, args.start + args.trials):
            task = Task.sample(task_name, seed)
            model = task.model(assets)
            for method in args.methods:
                directory = args.output / task_name / str(seed) / method
                directory.mkdir(parents=True, exist_ok=True)
                path = directory / "result.json"
                if path.exists():
                    raise FileExistsError(
                        f"Choose a new output folder to avoid mixing runs: {path}"
                    )
                episode = Episode(task, model)
                rejection = None
                info = {}
                if method != "ocbench" and method not in planners:
                    from _franka_planning import TaskPlanner

                    planners[method] = TaskPlanner(
                        model, episode.data, directory, method == "datafarm"
                    )
                try:
                    if method == "ocbench":
                        rng = np.random.default_rng([seed, TASKS.index(task_name), 42])
                        episode.ocbench(rng)
                    else:
                        planner = planners[method]
                        commands, timing = planner.plan(task, model, episode.data)
                        info = dict(ik=planner.ik_records, legs=planner.leg_records, timing=timing)
                        for action in commands:
                            episode.step(action)
                except RuntimeError as exc:
                    rejection = str(exc)
                    print("Rejected", rejection, flush=True)
                result = episode.finish(directory / "trajectory.npz", rejection)
                result.update(
                    task=task_name,
                    seed=seed,
                    method=method,
                    start=task.start.tolist(),
                    goal=task.goal.tolist(),
                    yaw=task.yaw,
                )
                if info:
                    (directory / "planning.json").write_text(json.dumps(info, indent=2))
                path.write_text(json.dumps(result, indent=2))
                print(
                    "Trial",
                    task_name,
                    seed,
                    method,
                    result["success"],
                    result["reason"],
                    flush=True,
                )


def summarize(rows):
    summary = {}
    for name in [*dict.fromkeys(r["task"] for r in rows), "pooled"]:
        summary[name] = {}
        for method in dict.fromkeys(r["method"] for r in rows):
            group = [
                r for r in rows if r["method"] == method and (name == "pooled" or r["task"] == name)
            ]
            if not group:
                raise ValueError("Missing trials")
            wins = sum(r["success"] for r in group)
            retried = [r for r in group if r["retry_steps"]]
            summary[name][method] = dict(
                successes=wins,
                trials=len(group),
                rate=wins / len(group),
                retried=len(retried),
                retries=sum(len(r["retry_steps"]) for r in group),
                recovered=sum(r["success"] for r in retried),
            )
    return summary


def report(args):
    rows = []
    for name in args.tasks:
        for seed in range(args.start, args.start + args.trials):
            for method in args.methods:
                r = json.loads(
                    (args.output / name / str(seed) / method / "result.json").read_text()
                )
                if (r["task"], r["seed"], r["method"]) != (name, seed, method):
                    raise ValueError("Mismatched trial")
                rows.append(r)
    summary = summarize(rows)
    (args.output / "trials.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, methods in summary.items():
        print(name, {k: f"{v['successes']}/{v['trials']}" for k, v in methods.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "report", "video"))
    parser.add_argument("--output", type=Path, default=Path("work/franka"))
    parser.add_argument("--asset-cache", type=Path, default=Path("work/assets"))
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()
    if args.trials <= 0 or args.start < 0:
        parser.error("Expected positive trials and nonnegative seed")
    if args.methods is None:
        args.methods = METHODS[:2] if args.action == "video" else METHODS
    if args.action == "video":
        from _franka_video import render

        render(args)
    elif args.action == "run":
        evaluate(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
