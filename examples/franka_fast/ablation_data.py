"""Generate paired DROID microwave trajectories with one heuristic removed at a time."""

import argparse
import csv
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import retention_data as rd
from _franka_tasks import Task
from _ocbench import ABLATIONS
from _pick_place_scene import fetch_assets
from franka_benchmark import read_result, run_trial

TASK = "open_microwave"
VARIANTS = ("intact", *ABLATIONS)
ROOT = Path("work/ablate")


def generate(job):
    root, variant, seed = job
    folder = root / variant
    traces, replay = folder / "traces", folder / "replay"
    trial = Path(TASK) / str(seed) / "ocbench"
    if not (traces / trial / "result.json").is_file():
        task = Task.sample(TASK, seed)
        model = task.model(fetch_assets(Path("work/assets")), droid_mount=True)
        run_trial(
            traces,
            task,
            seed,
            "ocbench",
            model,
            {},
            droid=True,
            omit=None if variant == "intact" else variant,
        )
    if not (replay / trial / "result.json").is_file():
        rd.replay("ocbench", TASK, seed, root=traces, destination=replay, allow_tracking=True)


def record(root, variant, seed):
    folder = root / variant
    trial = Path(TASK) / str(seed) / "ocbench"
    original = read_result(folder / "traces", TASK, seed, "ocbench", droid=True)
    if (original.get("omit") or "intact") != variant:
        raise ValueError("Mismatched demonstration variant")
    path = folder / "replay" / trial
    replayed = json.loads((path / "result.json").read_text())
    valid = rd.eligible(original, True) and rd.eligible(replayed, True)
    if valid and not (path / "targets.npz").is_file():
        raise ValueError(f"Missing targets for {variant}, seed {seed}")
    return dict(
        variant=variant,
        seed=seed,
        passed_50hz=original["success"],
        passed_both=original["success"] and replayed["success"],
        physical=valid,
        seconds=original["seconds"],
        waits=original["gate_ticks"],
        failure_50hz=original["reason"],
        failure_15hz=replayed["reason"] if rd.eligible(original, True) else None,
    )


def shared_seeds(rows, count=50):
    available = {
        v: {r["seed"] for r in rows if r["variant"] == v and r["physical"]} for v in VARIANTS
    }
    common = set.intersection(*available.values())
    common &= {r["seed"] for r in rows if r["variant"] == "intact" and r["passed_both"]}
    if len(common) < count:
        raise ValueError(f"Need {count} shared successes. Have {len(common)}")
    return sorted(common)[:count]


def select(root, stop):
    rows = [record(root, v, s) for s in range(stop) for v in VARIANTS]
    seeds = shared_seeds(rows)
    selected = root / "selected"
    selected.mkdir(exist_ok=True)
    for row in rows:
        seed, method = row["seed"], row["variant"]
        row["index"] = None
        row["changed"] = None
        if seed not in seeds:
            continue
        row["index"] = seeds.index(seed)
        path = Path("replay") / TASK / str(seed) / "ocbench"
        source = root / method / path
        target = selected / TASK / str(seed) / method
        target.mkdir(parents=True, exist_ok=True)
        for file in ["targets.npz", "trajectory.npz"]:
            shutil.copyfile(source / file, target / file)
        with (
            np.load(source / "targets.npz") as a,
            np.load(root / "intact" / path / "targets.npz") as b,
        ):
            row["changed"] = not np.array_equal(a["actions"], b["actions"])
    with (selected / "screen.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (selected / "seeds.json").write_text(json.dumps(seeds) + "\n")
    (selected / "variants.txt").write_text("".join(v + "\n" for v in VARIANTS))
    print("Variant, strict passes, physical passes, changed training actions")
    for variant in VARIANTS:
        data = [r for r in rows if r["variant"] == variant]
        print(
            variant,
            sum(r["passed_both"] for r in data),
            sum(r["physical"] for r in data),
            sum(bool(r["changed"]) for r in data),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("generate", "select", "render"))
    p.add_argument("--index", type=int)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--stop", type=int, default=144)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.action == "generate":
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = ((args.root, v, seed) for seed in range(args.stop) for v in VARIANTS)
            list(pool.map(generate, jobs))
    elif args.action == "render":
        if args.index is None or not 0 <= args.index < 5 * len(VARIANTS):
            p.error("Expected one shard of ten demonstrations")
        group, variant = divmod(args.index, len(VARIANTS))
        seeds = json.loads((rd.REPLAY / "seeds.json").read_text())
        if len(set(seeds)) != 50 or len(seeds) != 50:
            raise ValueError("Invalid matched seed list")
        rd.render(VARIANTS[variant], TASK, group * 10, group * 10 + 10, seeds=seeds)
    else:
        select(args.root, args.stop)
