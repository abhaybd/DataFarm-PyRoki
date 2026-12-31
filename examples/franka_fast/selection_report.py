"""Evaluate matched selection policies on the same held-out scenes as the prior study."""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from ablation_report import SEEDS, check_run, compare
from action_nll_report import PREVIOUS, read, write
from matplotlib.ticker import PercentFormatter
from original_report import STEPS, summarize
from paired import wilson
from retention_long_report import read_task
from selection import OUT
from selection_data import TASKS, VARIANTS
from selection_plot import COLORS, NAMES, ORDER, TITLES


def collect(root, source, partial):
    rows = []
    for step in STEPS:
        for arm in VARIANTS:
            for seed in SEEDS:
                suffix = "" if seed == 42 else f"-s{seed}"
                parent = f"droid-{arm}-{source}-50{suffix}-lora64"
                if partial and not (root / "runs" / f"{parent}-step{step}" / "complete").exists():
                    continue
                run = check_run(root, arm, seed, step, list(range(50)), task=source)
                for task in (source, "bowl", "tabletop"):
                    records = read_task(root, run, task, expanded=True)
                    if not records:
                        if partial:
                            continue
                        raise ValueError(f"Incomplete {task} for {run}")
                    rows.extend(
                        dict(source=source, arm=arm, step=step, training_seed=seed, **r)
                        for r in records
                    )
    return rows


def groups(rows, source):
    cells = defaultdict(dict)
    for r in rows:
        task = r["task"]
        key = (task, r["rig"], int(r["seed"]))
        for t in [task] if task == source else [task, "pooled"]:
            cell = cells[int(r["step"]), r["arm"], t].setdefault(key, {})
            seed = int(r["training_seed"])
            if seed in cell:
                raise ValueError("Duplicate trial")
            cell[seed] = int(r["completed"] in (True, "True"))
    return cells


def describe(source, rows, partial=False):
    baseline = [
        r
        for r in read(PREVIOUS / "original/trials.csv")
        if r["source"] == "untuned" and r["task"] in (source, "bowl", "tabletop")
    ]
    cells = groups(
        rows + [dict(r, arm="untuned", training_seed=s) for r in baseline for s in SEEDS], source
    )
    runs, rates, deltas = [], [], []
    for task in (source, "bowl", "tabletop", "pooled"):
        n = 200 if task == "pooled" else 100
        ref = cells[0, "untuned", task]
        if len(ref) != n:
            raise ValueError("Missing untuned reference")
        for step in (0, *STEPS):
            for arm in VARIANTS if step else ["untuned"]:
                data = cells[step, arm, task]
                complete = True
                for s in SEEDS if step else [42]:
                    flags = [g[s] for g in data.values() if s in g]
                    if len(flags) != n:
                        if not partial:
                            raise ValueError(f"Missing evaluation trials for {arm} {task}")
                        complete = False
                        continue
                    rate, lo, hi = wilson(sum(flags), n)
                    runs.append(
                        dict(
                            step=step,
                            arm=arm,
                            task=task,
                            training_seed=s if step else None,
                            wins=sum(flags),
                            n=n,
                            rate=rate,
                            lo95=lo,
                            hi95=hi,
                        )
                    )
                if not complete:
                    continue
                if data.keys() != ref.keys():
                    raise ValueError("Unmatched evaluation")
                info = dict(step=step, arm=arm, task=task)
                rates.append(dict(**info, **summarize(data)))
                if not step:
                    continue
                for name in ("untuned", "random", "high", "low"):
                    if name == arm:
                        continue
                    reference = ref if name == "untuned" else cells[step, name, task]
                    if partial and (
                        len(reference) != n or any(len(v) != 2 for v in reference.values())
                    ):
                        continue
                    result = compare(data, reference)
                    deltas.append(
                        dict(
                            **info,
                            reference=name,
                            delta=result["contribution"],
                            lo95=result["lo95"],
                            hi95=result["hi95"],
                            seed42=result["seed42"],
                            seed43=result["seed43"],
                        )
                    )
    return runs, rates, deltas


def plot(source, rates):
    lookup = {(r["task"], r["arm"], r["step"]): r for r in rates}
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.6), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.80, bottom=0.095, wspace=0.20, hspace=0.28)
    fig.text(
        0.036, 0.93, TITLES[source] + "   /   Matched LoRA-64 policies", size=17, weight="bold"
    )
    fig.text(
        0.036,
        0.882,
        "50 demos   ·   2 training seeds   ·   100 test scenes per task   ·   95% intervals",
        size=10,
        color="#345265",
    )
    for ax, task, title in zip(
        axes.flat,
        (source, "pooled", "bowl", "tabletop"),
        ("Training task", "Held-out placement", "Brick into bowl", "Tall block into bowl"),
        strict=True,
    ):
        base = lookup[task, "untuned", 0]
        ax.axhline(base["rate"], lw=1, color="#6b7377", ls="--")
        for j, (arm, label, c) in enumerate(zip(ORDER, NAMES, COLORS, strict=True)):
            selected = [base] + [lookup[task, arm, s] for s in STEPS]
            mu, lo, hi = np.array([[r[k] for k in ("rate", "lo95", "hi95")] for r in selected]).T
            # Small display offsets separate intervals at the same checkpoint.
            x = np.array([0, *STEPS]) + np.array([0, 1, 1]) * ((j - 2.5) * 36)
            ax.errorbar(
                x,
                mu,
                yerr=[mu - lo, hi - mu],
                label=label,
                color=c,
                capsize=2,
                lw=1.55 if j < 3 else 1.2,
                ls="-" if j < 3 else ":",
                marker="o",
                ms=4,
                elinewidth=1,
            )
        ax.set_title(title, loc="left", size=11, weight="bold")
        ax.set_xticks([0, *STEPS], ["0", "750", "3,000"])
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(axis="y", alpha=0.2)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=6,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.875),
        frameon=False,
        fontsize=9,
    )
    fig.text(0.52, 0.02, "Training steps", ha="center", size=10)
    fig.savefig(OUT / source / "success.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=TASKS)
    p.add_argument("--root", type=Path, default=Path("work/selection"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--partial", action="store_true")
    mode.add_argument("--from-trials", action="store_true")
    a = p.parse_args()
    out = (a.root / "partial" if a.partial else OUT) / a.task
    out.mkdir(exist_ok=True, parents=True)
    trials = read(out / "trials.csv") if a.from_trials else collect(a.root, a.task, a.partial)
    runs, rates, deltas = describe(a.task, trials, a.partial)
    if not a.from_trials and trials:
        write(out / "trials.csv", trials)
    write(out / "runs.csv", runs)
    write(out / "rates.csv", rates)
    if deltas:
        write(out / "deltas.csv", deltas)
    if not a.partial:
        plot(a.task, rates)
    print(a.task, len(trials), "trials")
    for r in rates:
        if r["task"] in (a.task, "pooled"):
            print(r["step"], r["task"], r["arm"], round(100 * r["rate"], 2))
