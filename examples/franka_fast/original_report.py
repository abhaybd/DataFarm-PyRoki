"""Paired upstream versus port comparison for two DROID LoRA-64 training tasks."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from ablation_report import SEEDS, check_run, compare, write
from paired import mean_interval, wilson
from retention_long_report import TASKS as EVAL_TASKS
from retention_long_report import TITLES, read_task

TASKS = ("open_microwave", "block")
STEPS = (750, 3000)
LABELS = {
    "datafarm": "JAX port",
    "original": "Upstream",
    "original_js": "Upstream · joint goals",
}
ROOT = Path("work/original")
OUT = Path("docs/results/franka_retention/original")


def summarize(rows):
    """Bootstrap scenes, averaging repeated fits within each scene first."""
    groups = {}
    for (task, rig, _), results in sorted(rows.items()):
        groups.setdefault((task, rig), []).append(np.mean(list(results.values())))
    if len(set(map(len, groups.values()))) != 1:
        raise ValueError("Expected equally sized camera strata")
    rate, lo, hi = mean_interval(list(groups.values()))
    return dict(scenes=len(rows), rate=rate, lo95=lo, hi95=hi)


def paired_rates(trials, variants):
    rates, contrasts = [], []
    for source, methods in variants.items():
        for task in (source, "bowl", "tabletop", "pooled"):
            tasks = ("bowl", "tabletop") if task == "pooled" else (task,)
            before = {}
            for step in (0, *STEPS):
                for m in methods if step else ["untuned"]:
                    group = {}
                    for r in trials:
                        if (
                            r["source"] != (source if step else "untuned")
                            or r["method"] != m
                            or r["step"] != step
                            or r["task"] not in tasks
                        ):
                            continue
                        key = (r["task"], r["rig"], r["seed"])
                        result = group.setdefault(key, {})
                        seed = r["training_seed"]
                        if seed in result:
                            raise ValueError("Duplicate evaluation")
                        result[seed] = int(r["completed"])
                    expected = set(SEEDS) if step else {None}
                    if len(group) != 100 * len(tasks) or any(
                        set(x) != expected for x in group.values()
                    ):
                        raise ValueError(f"Incomplete {source} {m} {task} {step}")
                    info = dict(source=source, method=m, step=step, task=task)
                    rates.append(dict(**info, **summarize(group)))
                    if not step:
                        before = {k: dict.fromkeys(SEEDS, v[None]) for k, v in group.items()}
                        continue
                    if m == "datafarm":
                        port = group
                    for label, ref in [("untuned", before), ("datafarm", port)]:
                        if m == label:
                            continue
                        result = compare(group, ref)
                        contrasts.append(
                            dict(
                                **info,
                                reference=label,
                                delta=result["contribution"],
                                lo95=result["lo95"],
                                hi95=result["hi95"],
                                seed42=result["seed42"],
                                seed43=result["seed43"],
                            )
                        )
    return rates, contrasts


def collect(root, previous, variants):
    trials, runs = [], []

    def add(folder, run, source, method, step, seed, tasks):
        info = dict(source=source, method=method, step=step, training_seed=seed)
        pooled = []
        for task in (*tasks, "pooled"):
            lifts = {}
            if task == "pooled":
                rows = pooled
            else:
                rows = read_task(folder, run, task, expanded=True)
                if not rows:
                    raise ValueError(f"Missing {task} results for {run}")
                if task == "block" or (step and task in ("bowl", "tabletop")):
                    path = folder / ("retention" if task == "block" else "rgb/filament") / run
                    first = 10000 if task == "block" else EVAL_TASKS[task][0]
                    for start in range(first, first + 100, 20):
                        shard = path / f"{task}-{start}" / "results.json"
                        for r in json.loads(shard.read_text()):
                            lifts[r["seed"]] = r["lift"]
                trials.extend(dict(**info, **r, lift=lifts.get(r["seed"])) for r in rows)
                if task in ("bowl", "tabletop"):
                    pooled.extend(rows)
            if rows:
                wins = sum(r["completed"] for r in rows)
                rate, lo, hi = wilson(wins, len(rows))
                runs.append(
                    dict(
                        **info,
                        task=task,
                        wins=wins,
                        n=len(rows),
                        lifts=sum(lifts.values()) if lifts else None,
                        rate=rate,
                        lo95=lo,
                        hi95=hi,
                        exhausted=sum(r["exhausted"] for r in rows),
                        after_success=sum(r["after_success"] for r in rows),
                    )
                )

    experiment = root / "experiment"
    add(previous, "untuned", "untuned", "untuned", 0, None, ["open_microwave", "bowl", "tabletop"])
    add(experiment, "untuned", "untuned", "untuned", 0, None, ["block"])
    for task, methods in variants.items():
        scenes = json.loads((root / "selected" / task / "seeds.json").read_text())
        if len(scenes) != 50 or len(set(scenes)) != 50:
            raise ValueError("Expected 50 matched demonstrations")
        for m in methods:
            for step in STEPS:
                for seed in SEEDS:
                    run = check_run(experiment, m, seed, step, scenes, task=task)
                    add(experiment, run, task, m, step, seed, [task, "bowl", "tabletop"])
    return trials, runs


def plot(rates, source, methods, out):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    titles = dict(TITLES, block="Block onto disc", pooled="Held-out bowl tasks · pooled")
    colors = ["#175c96", "#ca4b14", "#078274"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.14, top=0.8, hspace=0.34, wspace=0.12)
    title = "microwave opening" if source == "open_microwave" else "block placement"
    fig.text(0.085, 0.935, "LoRA-64 trained on " + title, size=19, weight="bold")
    for ax, task in zip(axes.flat, (source, "pooled", "bowl", "tabletop"), strict=True):
        ax.set_title(titles[task], loc="left", fontsize=13, fontweight="bold")
        for i, m in enumerate(methods):
            rows = [
                r
                for r in rates
                if r["source"] == source and r["task"] == task and r["method"] in (m, "untuned")
            ]
            x, y, lo, hi = np.array(
                [[r[k] for r in rows] for k in ("step", "rate", "lo95", "hi95")]
            )
            name = LABELS[m]
            if m == "original":
                name += " · pose goals" if source == TASKS[0] else " · cuTAMP"
            ax.plot(x, y, color=colors[i], lw=2, marker="os^"[i], label=name)
            # Separate overlapping interval bars horizontally. Data markers stay at the true step.
            offset = 32 * (i - (len(methods) - 1) / 2)
            ax.errorbar(
                x[1:] + offset,
                y[1:],
                yerr=[(y - lo)[1:], (hi - y)[1:]],
                fmt="none",
                capsize=4,
                color=colors[i],
                lw=1.4,
            )
        ax.errorbar(
            [0], [y[0]], yerr=[[y[0] - lo[0]], [hi[0] - y[0]]], fmt="o", color="#424c5e", capsize=4
        )
        ax.set_xticks([0, 750, 3000], ["Untuned", "750", "3,000"])
        ax.set_yticks(np.arange(0, 1.01, 0.25))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(-0.025, 1.04)
        ax.grid(axis="y", alpha=0.22)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(),
        ncol=len(methods),
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.075, 0.914),
    )
    fig.text(
        0.085,
        0.045,
        "Success vs. steps  ·  95% scene bootstrap CIs  ·  100 scenes per task, two seeds",
        color="#435064",
    )
    fig.savefig(out / f"{source}.png", dpi=175)
    plt.close(fig)


def report(root, previous, out):
    variants = {t: (root / "selected" / t / "variants.txt").read_text().splitlines() for t in TASKS}
    if variants != {TASKS[0]: list(LABELS), TASKS[1]: list(LABELS)[:2]}:
        raise ValueError("Unexpected training grid")
    trials, runs = collect(root, previous, variants)
    rates, deltas = paired_rates(trials, variants)
    out.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        shutil.copyfile(root / "selected" / task / "screen.csv", out / f"{task}_screen.csv")
        plot(rates, task, variants[task], out)
    for name, rows in dict(trials=trials, runs=runs, rates=rates, deltas=deltas).items():
        write(out / f"{name}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--previous", type=Path, default=Path("work/retention/constant"))
    p.add_argument("--out", type=Path, default=OUT)
    report(**vars(p.parse_args()))
