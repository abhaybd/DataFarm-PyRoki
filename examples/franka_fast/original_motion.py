"""Describe executed training trajectories and the inputs to upstream retiming."""

import argparse
import json
from pathlib import Path

import numpy as np
from ablation_report import write
from original_report import OUT, ROOT, TASKS


def profile(folder):
    with np.load(folder / "trajectory.npz") as trace, np.load(folder / "targets.npz") as labels:
        q = trace["qpos"][labels["ticks"], :7]
        gripper = labels["actions"][:, 7]
    transitions = np.flatnonzero(np.diff(gripper)) + 1
    if len(transitions) != 2 or gripper[0] or gripper[-1]:
        raise ValueError(f"Expected a single grasp at {folder}")
    samples = []
    for stroke in np.split(q, transitions):
        u = np.linspace(0, 1, len(stroke))
        samples.append(np.stack([np.interp(np.linspace(0, 1, 101), u, j) for j in stroke.T]))
    dq = np.diff(q, axis=0)
    return np.hstack(samples), dict(
        seconds=len(q) / 15,
        joint_path_rad=np.linalg.norm(dq, axis=1).sum(),
        rms_joint_speed_rad_s=15 * np.sqrt(np.mean(dq**2)),
    )


def describe(root, task):
    data = root / "selected" / task
    rows = []
    methods = (data / "variants.txt").read_text().splitlines()
    for scene in json.loads((data / "seeds.json").read_text()):
        ref, _ = profile(data / str(scene) / "datafarm")
        for m in methods:
            q, metrics = profile(data / str(scene) / m)
            source = root / "port" if m == "datafarm" else root
            path = source / "droid-traces" / task / str(scene) / m
            raw = json.loads((path / "planning.json").read_text())
            intervals = [leg["optimized_dt"] for leg in raw["legs"] if "optimized_dt" in leg]
            if intervals and any(leg["optimized_steps"] != 32 for leg in raw["legs"]):
                raise ValueError("Unexpected cuRobo waypoint count")
            approach, transport, retreat = [r["duration"] for r in raw["timing"]]
            rows.append(
                dict(
                    task=task,
                    seed=scene,
                    method=m,
                    **metrics,
                    phase_rmse_rad=np.sqrt(np.mean((q - ref) ** 2)),
                    wrist_gap_at_close_rad=abs(q[-1, 101] - ref[-1, 101]),
                    wrist_gap_at_release_rad=abs(q[-1, 202] - ref[-1, 202]),
                    approach_s=approach,
                    transport_s=transport,
                    retreat_s=retreat,
                    median_leg_dt_s=0.15
                    if m == "datafarm"
                    else np.median(intervals)
                    if intervals
                    else None,
                )
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    rows = [row for t in TASKS for row in describe(args.root, t)]
    args.out.mkdir(exist_ok=True, parents=True)
    write(args.out / "motion.csv", rows)
    for task, method in sorted({(r["task"], r["method"]) for r in rows}):
        group = [r for r in rows if (r["task"], r["method"]) == (task, method)]
        print(
            task,
            method,
            len(group),
            {
                k: round(float(np.median([r[k] for r in group])), 4)
                for k in list(group[0])[3:]
                if group[0][k] is not None
            },
        )
