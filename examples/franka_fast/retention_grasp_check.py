"""Independently check that reported placements include bilateral gripper contact during lift."""

import argparse
import csv
from pathlib import Path

import mujoco as mj
import numpy as np
from _pick_place_scene import fetch_assets
from retention import Probe


def verify(root, folder):
    with (folder / "trials.csv").open() as f:
        rows = list(csv.DictReader(f))
    checks = []
    for row in rows:
        if row["reached"] != "True":
            continue
        seed = int(row["seed"])
        task = row["task"]
        directory = root / row["condition"] / row["run"]
        (path,) = directory.glob(f"{task}-*/{seed}.npz")
        ep = Probe(task, seed, fetch_assets(Path("work/assets")))
        m, d = ep.model, ep.data
        obj = m.body("object").id
        pads = {m.body(f"rq_{side}_pad").id for side in ("left", "right")}
        with np.load(path) as trace:
            q = trace["qpos"]
            raised = np.where((q[1:, 17] - q[0, 17] > 0.05) & (trace["ctrl"][:, -1] > 127))[0] + 1
            # A separate diagnostic for decode failures after a physical release.
            # This does not override aborted rollouts in the benchmark.
            stable = (
                len(q) >= 26
                and np.max(np.linalg.norm(q[-26:, 15:18] - q[-1, 15:18], axis=1)) < 0.005
            )
            released = (
                len(q) >= 26
                and np.max(q[-26:, [7, 11]]) < 0.1
                and not np.any(trace["ctrl"][-25:, 7] > 127)
            )
        longest = streak = last = 0
        for i in raised:
            d.qpos[:] = q[i]
            mj.mj_fwdPosition(m, d)
            contacts = set()
            for c in d.contact:
                pair = set(m.geom_bodyid[c.geom])
                if obj in pair and c.dist <= 0:
                    contacts.update(pair)
            if pads <= contacts:
                streak = streak + 1 if i == last + 1 else 1
                last = i
                longest = max(streak, longest)
        checks.append(
            dict(
                task=task,
                condition=row["condition"],
                run=row["run"],
                seed=seed,
                longest_bilateral_ticks=longest,
                completed=row["pick_place"] == "True",
                exhausted=row["reason"] == "FAST retries exhausted",
                stable_release=bool(stable and released and longest >= 5),
            )
        )
    with (folder / "grasp.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "task",
                "condition",
                "run",
                "seed",
                "longest_bilateral_ticks",
                "completed",
                "exhausted",
                "stable_release",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(checks)
    print(folder, sum(c["longest_bilateral_ticks"] >= 5 for c in checks), "/", len(checks))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("rgb"))
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--transfer", type=Path, help="Report paired stable-release differences")
    args = p.parse_args()
    for folder in args.folders:
        verify(args.root, folder)
    if args.transfer:
        from retention_transfer import paired_methods

        paired_methods(args.transfer, stable=True)
