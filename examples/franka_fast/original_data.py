"""Generate and validate TiPToP demonstrations alongside matched PyRoki rollouts."""

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import retention_data as rd
from _franka_tasks import Task
from _pick_place_scene import fetch_assets
from franka_benchmark import read_result, run_trial
from policy_score import score_trace

TASK = "open_microwave"
ROOT = Path("work/original")
MODES = ("original", "original_js")
REFERENCE = Path(
    "work/retention/constant/runs/droid-datafarm-open_microwave-50-lora64/manifest.json"
)


def candidates(root, reference):
    previous = json.loads(reference.read_text())["seeds"][TASK]
    if len(previous) != 50 or len(set(previous)) != 50:
        raise ValueError("Expected 50 distinct training scenes")
    folder = root / "port/droid-replay" / TASK
    extra = {int(p.parent.parent.name) for p in folder.glob("*/datafarm/targets.npz")}
    return previous + sorted(extra.difference(previous))


def generate(root, name, mode, seeds, target, source):
    if mode == "datafarm":
        root = root / "port"
        planners = {}
    else:
        import random

        import torch
        from original_planner import OriginalPlanner

        torch.manual_seed(42)

        planners = {mode: OriginalPlanner(source, mode=mode)}

    traces = root / "droid-traces"
    replay = root / "droid-replay"
    count = 0
    for seed in seeds:
        trial = Path(name) / str(seed) / mode
        before = time.monotonic()
        if not (traces / trial / "result.json").exists():
            if mode != "datafarm":
                torch.manual_seed(seed)
                np.random.seed(seed)
                random.seed(seed)
            task = Task.sample(name, seed)
            model = task.model(fetch_assets(Path("work/assets")), droid_mount=True)
            run_trial(traces, task, seed, mode, model, planners, droid=True)
        if not (replay / trial / "result.json").exists():
            rd.replay(mode, name, seed, root=traces, destination=replay, allow_tracking=True)
        original = read_result(traces, name, seed, mode, droid=True)
        row = json.loads((replay / trial / "result.json").read_text())
        count += int(rd.eligible(original, True) and rd.eligible(row, True))
        print(
            "Scene",
            seed,
            "elapsed",
            round(time.monotonic() - before, 2),
            "s",
            original["seconds"],
            original["reason"],
            row["reason"],
            "accepted",
            count,
            flush=True,
        )
        if count == target:
            break


def record(root, task, seed, mode):
    trial = Path(task) / str(seed) / mode
    if mode == "datafarm":
        root = root / "port"
    path = root / "droid-replay" / trial
    if not (path / "result.json").is_file():
        return None
    raw = read_result(root / "droid-traces", task, seed, mode, droid=True)
    replay = json.loads((path / "result.json").read_text())
    accepted = rd.eligible(raw, True) and rd.eligible(replay, True)
    if accepted and task == "block":
        for result, directory in [(raw, root / "droid-traces" / trial), (replay, path)]:
            if not score_trace(directory / "trajectory.npz", result, task)["pick_place"]:
                raise ValueError(f"Expected a lift and release in {directory}")
    duration = None
    if accepted:
        with np.load(path / "targets.npz") as targets:
            actions = targets["actions"]
            if not np.isfinite(actions).all() or actions.shape[1] != 8:
                raise ValueError("Invalid action labels")
            duration = len(actions) / 15
    return dict(
        task=task,
        seed=seed,
        method=mode,
        accepted=accepted,
        strict=raw["success"] and replay["success"],
        seconds=duration,
        reason=raw["reason"],
        replay_reason=replay["reason"] if rd.eligible(raw, True) else None,
        peak_error=raw["peak_tracking_rad"],
        index=None,
    )


def select(root, task, seeds, variants):
    folder = root / "selected" / task
    rows = []
    matched = []
    for seed in seeds:
        group = [record(root, task, seed, v) for v in variants]
        if any(r is None for r in group):
            break
        rows.extend(group)
        if all(r["accepted"] for r in group):
            for r in group:
                r["index"] = len(matched)
            matched.append(seed)
        if len(matched) == 50:
            break
    if len(matched) != 50 or len(set(matched)) != 50:
        raise ValueError(f"Found {len(matched)} shared scenes in {len(rows) // len(variants)}")
    for v in variants:
        source = root / "port" if v == "datafarm" else root
        for s in matched:
            trial = Path(str(s)) / v
            dst = folder / trial
            dst.mkdir(exist_ok=True, parents=True)
            for file in ("targets.npz", "trajectory.npz"):
                shutil.copyfile(source / "droid-replay" / task / trial / file, dst / file)
    (folder / "variants.txt").write_text("".join(v + "\n" for v in variants))
    (folder / "seeds.json").write_text(json.dumps(matched) + "\n")
    with (folder / "screen.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(task, matched)


def render(index, task):
    variants = (rd.REPLAY / task / "variants.txt").read_text().splitlines()
    seeds = json.loads((rd.REPLAY / task / "seeds.json").read_text())
    if len(set(seeds)) != 50 or len(seeds) != 50 or not 0 <= index < 5 * len(variants):
        raise ValueError("Invalid seed list or shard")
    group, v = divmod(index, len(variants))
    rd.render(variants[v], task, 10 * group, 10 * group + 10, seeds=seeds)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("generate", "render", "select"))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--reference", type=Path, default=REFERENCE)
    p.add_argument("--source", type=Path, default=ROOT / "DATAFARM")
    p.add_argument("--mode", choices=(*MODES, "datafarm"), default="original")
    p.add_argument("--task", choices=(TASK, "block"), default=TASK)
    p.add_argument("--index", type=int)
    p.add_argument("--limit", type=int)
    p.add_argument("--target", type=int, default=50)
    p.add_argument("--seeds", type=int, nargs="+")
    args = p.parse_args()
    if args.action in ("generate", "select"):
        if args.task == "block" and args.mode == "original_js":
            p.error("The joint-target adaptation is for the microwave only")
        seeds = args.seeds or (
            list(range(200)) if args.task == "block" else candidates(args.root, args.reference)
        )
        if args.action == "generate":
            generate(args.root, args.task, args.mode, seeds[: args.limit], args.target, args.source)
        else:
            variants = ("datafarm", "original") if args.task == "block" else ("datafarm", *MODES)
            select(args.root, args.task, seeds, variants)
    elif args.action == "render":
        render(args.index, args.task)
