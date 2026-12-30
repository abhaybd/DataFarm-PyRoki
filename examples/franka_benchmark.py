"""Matched MuJoCo episodes for OCBench, PyRoki and DATAFARM on a Franka."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from _franka_assets import VERSION
from _franka_planning_config import baseline_clock, leg_grid
from _franka_rollout import Episode, RejectedRollout
from _franka_tasks import TASKS, Task
from _pick_place_scene import fetch_assets

RETIMER = "tiptop-013c27a4-jax"
DEFAULT_OUTPUT = Path("work/franka-tiptop")
METHODS = ("ocbench", "datafarm", "tamp")


def run_trial(output, task, seed, method, model, planners, *, droid=False, omit=None):
    if omit and (method != "ocbench" or task.name != "open_microwave"):
        raise ValueError("Only the microwave OCBench demo supports ablations")
    task_name = task.name
    directory = output / task_name / str(seed) / method
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "result.json"
    if path.exists():
        raise FileExistsError(f"Choose a new output folder to avoid mixing runs: {path}")
    options = {}
    if droid:
        from franka_fast.droid_sim import RESET

        options["home"] = RESET
    episode = Episode(task, model, **options)
    rejection = None
    info = {}
    if method != "ocbench" and method not in planners:
        from _franka_planning import TaskPlanner

        planners[method] = TaskPlanner(
            model, episode.data, directory, method == "datafarm", **options
        )
    try:
        if method == "ocbench":
            rng = np.random.default_rng([seed, TASKS.index(task_name), 42])
            episode.ocbench(rng, omit=omit)
        else:
            planner = planners[method]
            commands, timing = planner.plan(task, model, episode.data)
            info = dict(ik=planner.ik_records, legs=planner.leg_records, timing=timing)
            for action in commands:
                episode.step(action)
    except RejectedRollout as exc:
        rejection = str(exc)
        print("Rejected", rejection, flush=True)
    result = episode.finish(directory / "trajectory.npz", rejection)
    if omit:
        result["omit"] = omit
    if droid:
        result["protocol"] = "droid"
    result.update(
        assets=VERSION,
        task=task_name,
        seed=seed,
        method=method,
        start=task.start.tolist(),
        goal=task.goal.tolist(),
        yaw=task.yaw,
    )
    if method == "datafarm":
        result["retimer"] = RETIMER
    if method == "tamp":
        result["baseline_clock"] = baseline_clock()
    if method in ("datafarm", "tamp"):
        result.update(leg_grid())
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
    return result


def evaluate(args):
    assets = fetch_assets(args.asset_cache)
    planners = {}
    for name in args.tasks:
        for seed in range(args.start, args.start + args.trials):
            task = Task.sample(name, seed)
            model = task.model(assets)
            for method in args.methods:
                run_trial(args.output, task, seed, method, model, planners)


def read_result(root, name, seed, method, *, droid=False):
    row = json.loads((root / name / str(seed) / method / "result.json").read_text())
    if row.get("protocol") != ("droid" if droid else None):
        raise ValueError("Mismatched Franka mount and reset protocol")
    task = Task.sample(name, seed)
    if method == "datafarm" and row.get("retimer") != RETIMER:
        raise ValueError("Different DATAFARM retimer. Generate a fresh dataset with --output.")
    if method in ("datafarm", "tamp") and any(row.get(k) != v for k, v in leg_grid().items()):
        raise ValueError("Different planning grid. Generate a fresh dataset with --output.")
    if method == "tamp" and row.get("baseline_clock") != baseline_clock():
        raise ValueError("Different TAMP timing. Generate a fresh dataset with --output.")
    if (
        row.get("assets") != VERSION
        or (row["task"], row["seed"], row["method"]) != (name, seed, method)
        or row["start"] != task.start.tolist()
        or row["goal"] != task.goal.tolist()
        or row["yaw"] != task.yaw
    ):
        raise ValueError(f"Mismatched trial for {name}, seed {seed}, {method}")
    return row


def demos(args):
    """Select the first N successes. Only generate additional episodes if needed."""
    planners = {}
    manifest = []
    for name in args.tasks:
        for method in args.methods:
            successes = 0
            for seed in range(args.start, args.start + args.max_attempts):
                folder = Path(name) / str(seed) / method
                if (args.output / folder / "result.json").exists():
                    row = read_result(args.output, name, seed, method)
                else:
                    task = Task.sample(name, seed)
                    model = task.model(fetch_assets(args.asset_cache))
                    row = run_trial(args.output, task, seed, method, model, planners)
                if row["success"]:
                    path = folder / "trajectory.npz"
                    if not (args.output / path).is_file():
                        raise FileNotFoundError(path)
                    manifest.append([name, method, seed, path])
                    successes += 1
                    if successes == args.trials:
                        break
            else:
                raise RuntimeError(f"Only {successes} demos for {name}, {method}")
    with (args.output / "demos.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["task", "method", "seed", "trajectory"])
        writer.writerows(manifest)


def object_goal(row):
    """Sensitivity check without arm tracking or the mug center-height cutoff."""
    if row["task"] == "mug":
        return row["supported"] and row["threaded"]
    return row["reached"]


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
                reached=sum(r["reached"] for r in group),
                object_goal=sum(object_goal(r) for r in group),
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
                rows.append(read_result(args.output, name, seed, method))
    summary = summarize(rows)
    (args.output / "trials.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    fields = [
        "task",
        "seed",
        "method",
        "success",
        "reason",
        "reached",
        "object_goal",
        "seconds",
        "retries",
        "gate_ticks",
        "peak_tracking_rad",
        "penetration_m",
        "violation_rad",
        "travel",
        "height_m",
        "supported",
        "threaded",
    ]
    with (args.output / "trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                dict(
                    row,
                    object_goal=object_goal(row),
                    retries=len(row["retry_steps"]),
                    height_m=row["xyz"][2] if "xyz" in row else None,
                )
            )
    for name, methods in summary.items():
        print(name, {k: f"{v['successes']}/{v['trials']}" for k, v in methods.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "report", "video", "demos"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--asset-cache", type=Path, default=Path("work/assets"))
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument(
        "--max-attempts", type=int, default=100, help="Per task and method for demos"
    )
    args = parser.parse_args()
    if args.trials <= 0 or args.start < 0:
        parser.error("Expected positive trials and nonnegative seed")
    if args.methods is None:
        args.methods = METHODS[:2] if args.action == "video" else METHODS
    if len(set(args.methods)) != len(args.methods) or len(set(args.tasks)) != len(args.tasks):
        parser.error("Do not repeat methods or tasks")
    if args.action == "demos":
        demos(args)
    elif args.action == "video":
        from _franka_video import render

        render(args)
    elif args.action == "run":
        evaluate(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
