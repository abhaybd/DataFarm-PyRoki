"""Matched pick-and-place events with 95% Wilson intervals and paired renderer contrasts."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
from paired import bootstrap, wilson

STAGES = ("close", "lift", "pick_place")
NAMES = {"block": "Cube onto disc", "bowl": "Brick into bowl", "tabletop": "Tall block into bowl"}
COLORS = {"classic": "#8c4b2c", "filament": "#006e79"}


def plot(folder):
    with (folder / "trials.csv").open() as f:
        trials = [r for r in csv.DictReader(f) if r["run"] == "untuned"]
    tasks = list(dict.fromkeys(r["task"] for r in trials))
    fig, axes = plt.subplots(
        1, len(tasks), figsize=(4 * len(tasks) + 1, 4.1), squeeze=False, sharey=True
    )
    diffs = []
    for task, ax in zip(tasks, axes.flat, strict=True):
        pair = {}
        for j, (mode, color) in enumerate(COLORS.items()):
            rows = [r for r in trials if r["task"] == task and r["condition"] == mode]
            n = len(rows)
            if not n:
                raise ValueError("Both renderers required")
            pair[mode] = {(r["seed"], r["rig"]): r for r in rows}
            if len(pair[mode]) != n:
                raise ValueError("Duplicate scene")
            rates, low, high = np.array(
                [wilson(sum(r[stage] == "True" for r in rows), n) for stage in STAGES]
            ).T
            ax.errorbar(
                np.arange(3) + 0.045 * (2 * j - 1),
                rates,
                yerr=np.maximum(0, [rates - low, high - rates]),
                color=color,
                marker="o",
                lw=2,
                capsize=4,
                elinewidth=1.2,
                label=mode.title(),
            )
        a, b = pair["filament"], pair["classic"]
        if a.keys() != b.keys():
            raise ValueError("Unmatched scenes")
        for metric in (*STAGES, "reached", "success"):
            groups = []
            for side in ("left", "right"):
                group = [k for k in a if k[1] == side]
                if len(group) * 2 != len(a):
                    raise ValueError("Unbalanced rig assignments")
                groups.append(
                    [
                        tuple(
                            {k: int(source[k][metric] == "True") for k in group}
                            for source in (a, b)
                        )
                    ]
                )
            delta, lo, hi = bootstrap(groups)
            diffs.append(
                dict(
                    task=task,
                    metric=metric,
                    n=len(a),
                    filament_minus_classic=delta,
                    lo95=lo,
                    hi95=hi,
                )
            )
        ax.set_title(f"{NAMES[task]}   ·   n = {n}", fontsize=11, pad=12)
        ax.set_xticks([0, 1, 2], ["Close", "Lift", "Place"])
        ax.set(xlim=(-0.28, 2.28), ylim=(-0.035, 1.04))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.25)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1))
    fig.subplots_adjust(
        left=0.07 if len(tasks) > 1 else 0.15, right=0.98, bottom=0.16, top=0.77, wspace=0.19
    )
    fig.savefig(folder / "phases.png", dpi=180)
    plt.close(fig)
    with (folder / "paired.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(diffs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(diffs)


def transfer_plot(folder, *, stable=False):
    """One before/after curve per method, sharing the same initial checkpoint."""
    methods = ("OCBench", "DATAFARM", "TAMP")
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.3), sharey=True)
    for task, color in (("bowl", "#006e79"), ("tabletop", "#8c4b2c")):
        with (folder / task / "filament" / "summary.csv").open() as f:
            stats = {r["run"]: r for r in csv.DictReader(f)}
        if stable:
            with (folder / task / "filament" / "grasp.csv").open() as f:
                audit = list(csv.DictReader(f))
        for ax, method in zip(axes, methods, strict=True):
            pair = [stats["untuned"], stats[f"droid-{method.lower()}-open_microwave-50"]]

            def bounds(row):
                if stable:
                    count = sum(
                        r["run"] == row["run"] and r["stable_release"] == "True" for r in audit
                    )
                    return wilson(count, int(row["trials"]))
                return tuple(float(row["pick_place_" + key]) for key in ("rate", "lo95", "hi95"))

            rate, lo, hi = np.array([bounds(row) for row in pair]).T
            ax.errorbar(
                np.arange(2) + (-0.03 if task == "bowl" else 0.03),
                rate,
                yerr=np.maximum(0, [rate - lo, hi - rate]),
                color=color,
                marker="o",
                capsize=4,
                lw=2,
                elinewidth=1.3,
                label=NAMES[task],
            )
            ax.set_title(method, fontsize=12, pad=10)
            ax.set_xticks([0, 1], ["Untuned", "3,000 steps"])
            ax.set(xlim=(-0.25, 1.25), ylim=(-0.04, 1.03))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis="y", alpha=0.25)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=6)
    axes[0].set_ylabel("Stable release in bowl" if stable else "Completed pick-and-place")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.14, top=0.77, wspace=0.2)
    fig.savefig(folder / ("stable.png" if stable else "retention.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--transfer", action="store_true")
    args = p.parse_args()
    if args.transfer:
        transfer_plot(args.folder)
        transfer_plot(args.folder, stable=True)
    else:
        plot(args.folder)
