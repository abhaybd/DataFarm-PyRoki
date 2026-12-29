"""Compare requested and unrequested events within the same scene, preserving camera balance."""

import argparse
import csv
from pathlib import Path

from paired import bootstrap
from retention_report import load


def contrasts(root, run, start):
    for event, control in (
        ("reach", "reach_control"),
        ("topple_block", "topple_control"),
        ("two_red", "two_blue"),
    ):
        first = start + (1000 if event == "two_red" else 0)
        a, b = [load(root, run, t, first, 60) for t in (event, control)]
        if any(
            a[i]["rig"] != b[i]["rig"] or a[i]["seconds_budget"] != b[i]["seconds_budget"]
            for i in a
        ):
            raise ValueError("Unmatched camera or clock")
        if event == "two_red":
            # In the two-cube experiment both prompts have their own correct goal.
            # Average correctness within scene before resampling. Also measure
            # red-first preference independent of later motion violations.
            metrics = {
                "correct_per_prompt": (
                    {i: (int(a[i]["success"]) + int(b[i]["success"])) / 2 for i in a},
                    dict.fromkeys(a, 0),
                ),
                "both_correct": (
                    {i: int(a[i]["success"] and b[i]["success"]) for i in a},
                    dict.fromkeys(a, 0),
                ),
                "red_first_gap": (
                    {i: int(a[i]["first_color"] == "red") for i in a},
                    {i: int(b[i]["first_color"] == "red") for i in b},
                ),
            }
        else:
            metrics = {
                event + "_gap": (
                    {i: int(a[i]["success"]) for i in a},
                    {i: int(b[i]["success"]) for i in b},
                )
            }
        for metric, (x, y) in metrics.items():
            groups = []
            for side in ("left", "right"):
                keys = [i for i in a if a[i]["rig"] == side]
                if len(keys) != 30:
                    raise ValueError("Expected 30 trials per rig")
                groups.append([({k: x[k] for k in keys}, {k: y[k] for k in keys})])
            yield run, metric, *bootstrap(groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("retention"))
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--start", type=int, default=11000)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = [row for run in ["untuned", *args.runs] for row in contrasts(args.root, run, args.start)]
    with args.out.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["run", "metric", "estimate", "lo95", "hi95"])
        writer.writerows(data)
