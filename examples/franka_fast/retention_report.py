"""Summarize complete screens and pair retained successes by scene and rig."""

import argparse
import csv
import json
from pathlib import Path

from paired import bootstrap, wilson
from policy_score import exhausted, score_trace


def load(root, run, task, start, count):
    rows = {}
    for path in sorted((root / run).glob(f"{task}-*/results.json")):
        for row in json.loads(path.read_text()):
            seed = row["seed"]
            if not start <= seed < start + count:
                continue
            if (
                seed in rows
                or row["task"] != task
                or row["checkpoint"] != ("pi0_fast_droid" if run == "untuned" else run)
            ):
                raise ValueError(f"Duplicate or inconsistent trial in {path}")
            if row["success"] != (row["reason"] is None) or (row["success"] and not row["reached"]):
                raise ValueError(f"Inconsistent success flag in {path}")
            if exhausted(row) and "decode_after_success" not in row:
                row.update(
                    score_trace(path.parent / f"{seed}.npz", row, task, chunk=row.get("chunk", 8))
                )
            rows[seed] = row
    if set(rows) != set(range(start, start + count)):
        raise ValueError(f"Incomplete trials for {run}, {task}")
    return rows


def summarize(rows, reference, *, event="success"):
    if not rows or rows.keys() != reference.keys():
        raise ValueError("Unmatched scenes")
    for key, row in rows.items():
        if any(
            row[field] != reference[key][field]
            for field in ("task", "prompt", "seconds_budget", "rig", "seed")
        ):
            raise ValueError("Mismatched condition")
    before = {k: int(v[event]) for k, v in reference.items()}
    after = {k: int(v[event]) for k, v in rows.items()}
    retained = sum(before[k] * after[k] for k in rows)
    rigs = sorted({v["rig"] for v in rows.values()})
    groups = []
    counts = {}
    for rig in rigs:
        seeds = [k for k, v in rows.items() if v["rig"] == rig]
        counts[rig] = sum(after[k] for k in seeds)
        counts[f"{rig}_trials"] = len(seeds)
        if len(seeds) * len(rigs) != len(rows):
            raise ValueError("Expected balanced camera assignments")
        groups.append([({k: after[k] for k in seeds}, {k: before[k] for k in seeds})])
    rate, lo, hi = wilson(sum(after.values()), len(rows))
    delta, dl, dh = bootstrap(groups)
    wins = sum(before.values())
    return dict(
        wins=sum(after.values()),
        trials=len(rows),
        success=rate,
        lo95=lo,
        hi95=hi,
        **counts,
        reached=sum(r["reached"] for r in rows.values()),
        exhausted=sum(exhausted(r) for r in rows.values()),
        after_success=sum(r.get("decode_after_success", False) for r in rows.values()),
        before=wins,
        retained=retained,
        lost=wins - retained,
        gained=sum(after.values()) - retained,
        retention=retained / wins if wins else None,
        change=delta,
        change_lo95=dl,
        change_hi95=dh,
    )


def report(root, tasks, runs, start, count, out):
    result = []
    trials = []
    for task in tasks:
        reference = load(root, "untuned", task, start, count)
        for run in ["untuned", *runs]:
            rows = load(root, run, task, start, count)
            result.append(dict(task=task, run=run, **summarize(rows, reference)))
            for seed, r in sorted(rows.items()):
                trials.append(
                    dict(
                        task=task,
                        run=run,
                        seed=seed,
                        rig=r["rig"],
                        success=r["success"],
                        reached=r["reached"],
                        first_color=r.get("first_color"),
                        reason=r["reason"],
                        decode_exhausted=exhausted(r),
                        decode_after_success=r.get("decode_after_success", False),
                        resamples=sum(e["resamples"] for e in r["decode_retries"]),
                    )
                )
    out.mkdir(exist_ok=True, parents=True)
    for name, data in (("summary", result), ("trials", trials)):
        with (out / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("retention"))
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--start", type=int, default=10000)
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report(a.root, a.tasks, a.runs, a.start, a.count, a.out)
