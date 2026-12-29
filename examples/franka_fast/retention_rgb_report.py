"""Audit pick-and-place phases and paired renderer differences from saved 50 Hz trials."""

import argparse
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from _pick_place_scene import fetch_assets
from paired import wilson
from retention import Probe
from retention_report import summarize


def phases(folder, row):
    """Use only recorded states and commands. Object is the sole free joint after the hand."""
    with np.load(folder / f"{row['seed']}.npz") as trace:
        q, ctrl, dt = trace["qpos"], trace["ctrl"], float(trace["dt"])
    if q.shape != (len(ctrl) + 1, 22) or not np.isclose(dt, 0.02):
        raise ValueError("Expected a 50 Hz pick-and-place trace")
    closed = ctrl[:, -1] > 127
    raised = (q[1:, 17] - q[0, 17] > 0.05) & closed
    lifted = len(raised) >= 5 and np.any(
        np.convolve(raised.astype(int), np.ones(5), mode="valid") == 5
    )
    placed = row["reached"]
    if row["task"] in ("tabletop", "beside_tabletop"):
        # Recheck every trace with the same block-height-aware bowl cutoff.
        ep = Probe("tabletop", row["seed"], fetch_assets(Path("work/assets")))
        ep.data.qpos[:] = q[-1]
        mj.mj_forward(ep.model, ep.data)
        placed = bool(ep.task.outcome(ep.model, ep.data)[0])
    reason = row["reason"]
    if reason in (None, "task goal"):
        reason = None if placed else "task goal"
    released = bool(len(closed) and not closed[-1] and max(q[-1, 7], q[-1, 11]) < 0.1)
    return dict(
        close=bool(np.any(closed)),
        lift=bool(lifted),
        reached=placed,
        pick_place=bool(
            lifted
            and placed
            and released
            and reason in (None, "joint tracking", "joint limits", "collision")
        ),
        success=reason is None,
        reason=reason,
    )


def load(root, condition, run, task, start, count):
    records = {}
    for path in (root / condition / run).glob(task + "-*/results.json"):
        for row in json.loads(path.read_text()):
            seed = row["seed"]
            if not start <= seed < start + count:
                continue
            renderer, *extra = condition.split("-")
            if (
                row["renderer"] != renderer
                or row["resolution"] != [1280, 720]
                or row["mujoco"] != "4.2.0"
                or row["seconds_budget"] != 30
                or row.get("chunk", 8) != (4 if "4" in extra else 8)
                or row.get("hybrid", False) != ("hybrid" in extra)
                or row["checkpoint"] != ("pi0_fast_droid" if run == "untuned" else run)
                or task != row["task"]
                or seed in records
            ):
                raise ValueError(f"Inconsistent configuration in {path}")
            records[seed] = {**row, **phases(path.parent, row)}
    if set(records) != set(range(start, start + count)):
        raise ValueError(f"Incomplete {task} {run} {condition}")
    return records


def report(root, tasks, conditions, runs, start, count, out):
    trials, stats = [], []
    for task in tasks:
        for condition in conditions:
            ref = load(root, condition, "untuned", task, start, count)
            for run in ["untuned", *runs]:
                rows = ref if run == "untuned" else load(root, condition, run, task, start, count)
                key = dict(task=task, condition=condition, run=run)
                result = summarize(rows, ref)
                for field in ("close", "lift", "pick_place"):
                    result[field] = sum(row[field] for row in rows.values())
                for field in ("pick_place", "reached"):
                    change = summarize(rows, ref, event=field)
                    result[field + "_rate"] = change["success"]
                    for metric in (
                        "lo95",
                        "hi95",
                        "before",
                        "retained",
                        "change",
                        "change_lo95",
                        "change_hi95",
                    ):
                        result[field + "_" + metric] = change[metric]
                    if change["before"]:
                        _, low, high = wilson(change["retained"], change["before"])
                    else:
                        low, high = None, None
                    result[field + "_retention_lo95"] = low
                    result[field + "_retention_hi95"] = high
                stats.append(dict(**key, **result))
                for seed, row in sorted(rows.items()):
                    trials.append(
                        dict(
                            **key,
                            seed=seed,
                            **{
                                k: row[k]
                                for k in (
                                    "rig",
                                    "close",
                                    "lift",
                                    "reached",
                                    "pick_place",
                                    "success",
                                    "reason",
                                    "peak_z",
                                    "peak_tracking_rad",
                                    "penetration_m",
                                )
                            },
                            retries=sum(r["resamples"] for r in row["decode_retries"]),
                        )
                    )
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("summary", stats), ("trials", trials)):
        with (out / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    for row in stats:
        print(
            *(
                row[k]
                for k in (
                    "task",
                    "condition",
                    "run",
                    "trials",
                    "close",
                    "lift",
                    "reached",
                    "pick_place",
                    "wins",
                    "exhausted",
                )
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("rgb"))
    p.add_argument(
        "--tasks",
        nargs="+",
        choices=("block", "bowl", "tabletop", "beside_bowl", "beside_tabletop"),
        required=True,
    )
    p.add_argument("--conditions", nargs="+", default=["classic", "filament"])
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--start", type=int, default=10000)
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--out", type=Path, required=True)
    report(**vars(p.parse_args()))
