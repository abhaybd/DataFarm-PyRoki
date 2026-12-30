"""Matched DROID comparisons against untuned and step-matched full fine-tunes."""

import argparse
import csv
import json
from pathlib import Path

from paired import wilson
from regularization import LORA_STEPS, MIXES, RANKS, soup_name
from retention_long import EARLY_STEPS
from retention_long_report import LABELS, TASKS, TITLES, difference, read_task
from study import METHODS

SOUP_STEPS = (3000, 12000)
COLORS = dict(zip(METHODS, ("#007a70", "#4556ae", "#ad5126"), strict=True))


def full_name(method, step):
    suffix = "early" if step in EARLY_STEPS else "long"
    return f"droid-{method}-open_microwave-50-{suffix}-step{step}"


def variants():
    yield "untuned", 0, "untuned", None, None, "untuned"
    for method in METHODS:
        for step in sorted(set(SOUP_STEPS + LORA_STEPS)):
            full = full_name(method, step)
            yield method, step, "full", None, None, full
            if step in SOUP_STEPS:
                for mix in MIXES:
                    yield method, step, "soup", mix, None, soup_name(full, mix)
            if step in LORA_STEPS:
                for rank in RANKS:
                    run = f"droid-{method}-open_microwave-50-lora{rank}-step{step}"
                    yield method, step, "lora", None, rank, run


def check_training(root, run, reference, rank):
    def manifest(name):
        folder = root / "runs" / name
        if not (folder / "complete").exists():
            raise ValueError(f"Incomplete checkpoint {name}")
        return json.loads((folder / "manifest.json").read_text())

    actual, expected = manifest(run), manifest(reference)
    fields = (
        "initialization",
        "protocol",
        "steps",
        "batch",
        "seed",
        "seeds",
        "schedule",
        "warmup_steps",
        "initial_lr",
        "constant_lr",
    )
    if any(actual[k] != expected[k] for k in fields):
        raise ValueError(f"Unmatched training data or schedule for {run}")
    if actual["run"] != run or actual["lora_rank"] != rank or actual["lora_alpha"] != rank:
        raise ValueError(f"Wrong adapter metadata for {run}")


def collect(root, *, partial=False):
    summaries, trials, controls = [], [], {}
    for method, step, kind, mix, rank, run in variants():
        data = {t: read_task(root, run, t, expanded=True, mix=mix) for t in TASKS}
        missing = [task for task in TASKS if data[task] is None]
        if missing and (not partial or kind in ("untuned", "full")):
            raise ValueError(f"Missing batches for {run}: {missing}")
        if kind == "lora" and len(missing) < len(TASKS):
            check_training(root, run, full_name(method, step), rank)
        if data["bowl"] and data["tabletop"]:
            data["pooled"] = data["bowl"] + data["tabletop"]
        if kind in ("untuned", "full"):
            controls[run] = data
        key = dict(method=method, step=step, kind=kind, mix=mix, rank=rank, run=run)
        for task, rows in data.items():
            if not rows:
                continue
            if task != "pooled":
                trials.extend(dict(**key, **row) for row in rows)
            wins = sum(r["completed"] for r in rows)
            rate, lo, hi = wilson(wins, len(rows))
            stats = dict(
                **key,
                task=task,
                wins=wins,
                n=len(rows),
                rate=rate,
                lo95=lo,
                hi95=hi,
                exhausted=sum(r["exhausted"] for r in rows),
                after_success=sum(r["after_success"] for r in rows),
            )
            for label, name in (("untuned", "untuned"), ("full", full_name(method, step))):
                change = (None,) * 3
                if step and run != name:
                    change = difference(rows, controls[name][task])
                for field, value in zip(("delta", "lo95", "hi95"), change, strict=True):
                    stats[f"{field}_vs_{label}"] = value
            summaries.append(stats)
    return summaries, trials


def plot(rows, out, kind, tasks=("open_microwave", "pooled")):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import PercentFormatter

    soup = kind == "soup"
    steps = SOUP_STEPS if soup else LORA_STEPS
    ticks = ["Untuned", "0.25", "0.50", "0.75", "Full"] if soup else [*map(str, RANKS), "Full"]
    values = {(r["task"], r["run"]): r for r in rows}
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.4), sharex=True, sharey=True)
    for col, step in enumerate(steps):
        for idx, task in enumerate(tasks):
            ax = axes[idx, col]
            base = values[task, "untuned"]
            ax.axhline(base["rate"], color="#374151", lw=1.1, linestyle="--", label="Untuned")
            if soup:
                ax.errorbar(
                    0,
                    base["rate"],
                    yerr=[[base["rate"] - base["lo95"]], [base["hi95"] - base["rate"]]],
                    fmt="o",
                    color="#374151",
                    capsize=3,
                )
            else:
                ax.axvline(2.5, color="0.75", lw=1)
            for i, method in enumerate(METHODS):
                full = full_name(method, step)
                names = (
                    ["untuned", *(soup_name(full, m) for m in MIXES), full]
                    if soup
                    else [
                        *(f"droid-{method}-open_microwave-50-lora{r}-step{step}" for r in RANKS),
                        full,
                    ]
                )
                points = [values.get((task, name), {}) for name in names]
                y, lo, hi = np.asarray(
                    [[p.get(k, np.nan) for k in ("rate", "lo95", "hi95")] for p in points]
                ).T
                x = np.arange(len(y), dtype=float) + (i - 1) * 0.055
                if soup:
                    x[0] = 0
                line = slice(None) if soup else slice(-1)
                marks = slice(1, None) if soup else slice(None)
                ax.plot(x[line], y[line], color=COLORS[method], lw=2, label=LABELS[method])
                ax.errorbar(
                    x[marks],
                    y[marks],
                    yerr=np.maximum(0, [y[marks] - lo[marks], hi[marks] - y[marks]]),
                    fmt="o",
                    ms=4,
                    capsize=3,
                    color=COLORS[method],
                    elinewidth=1,
                )
            ax.set_title(f"{TITLES[task]}   ·   {step:,} steps   ·   n = {base['n']}", fontsize=12)
            ax.set_xticks(range(len(ticks)), ticks)
            ax.set(ylim=(-0.03, 1.03), xlim=(-0.23, len(ticks) - 0.77))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.tick_params(length=0, pad=6, labelbottom=True)
            ax.grid(axis="y", alpha=0.22)
            ax.spines[:].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    fig.supxlabel(
        "Fine-tuned weight fraction"
        if soup
        else "LoRA rank     ·     Full = full fine-tune at the same step",
        fontsize=11,
    )
    fig.supylabel("Task success with 95% Wilson intervals", fontsize=11)
    fig.tight_layout(rect=(0.015, 0.02, 1, 0.95))
    fig.savefig(out, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--partial", action="store_true", help="Include completed tasks during a run")
    args = p.parse_args()
    summary, trials = collect(args.root, partial=args.partial)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, rows in (("summary", summary), ("trials", trials)):
        with (args.out / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for kind in ("soup", "lora"):
        plot(summary, args.out / f"{kind}.png", kind)
        plot(summary, args.out / f"{kind}_placements.png", kind, ("bowl", "tabletop"))
    for row in summary:
        if row["task"] in ("open_microwave", "pooled"):
            print(row["run"], row["task"], f"{row['wins']}/{row['n']}")
