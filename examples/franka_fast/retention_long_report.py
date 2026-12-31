"""Report completed DROID evaluations as snapshots arrive, without conditioning on prior wins."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from paired import bootstrap, wilson
from retention_long import EARLY_STEPS, REFERENCE_STEP, STEPS, checkpoint_name
from study import METHODS

PILOT = Path("docs/results/franka_retention")
TASKS = {"open_microwave": (10000, 20), "bowl": (13000, 60), "tabletop": (14000, 60)}
TITLES = {
    "open_microwave": "Open microwave",
    "bowl": "Brick into bowl",
    "tabletop": "Tall block into bowl",
    "pooled": "Both placements",
}
LABELS = {"ocbench": "OCBench", "datafarm": "DATAFARM", "tamp": "TAMP"}


def read_task(root, run, task, *, expanded=False, mix=None):
    """Keep the same 20-scene inference batches and seed-to-rig assignments as the pilot."""
    start, original = (10000, 20) if task == "block" else TASKS[task]
    n = 100 if expanded else original
    source = task in ("open_microwave", "block")
    event = "reached" if task == "open_microwave" else "pick_place"
    rows = []
    first_seed = start
    checkpoint = run
    if run == "untuned" and task == "block":
        checkpoint = "pi0_fast_droid"
    elif run == "untuned":
        folder = PILOT / "source" if source else PILOT / "transfer" / task / "filament"
        with (folder / "trials.csv").open() as f:
            rows = [r for r in csv.DictReader(f) if r["run"] == run]
        for row in rows:
            row["seed"] = int(row["seed"])
            for field in (event, "success", "decode_exhausted", "decode_after_success"):
                row[field] = row[field] == "True"
        # Only the original untuned trials live in the pilot CSVs.
        first_seed += original
        checkpoint = "pi0_fast_droid"
    folder = root / ("retention" if source else "rgb/filament") / run
    for first in range(first_seed, start + n, 20):
        path = folder / f"{task}-{first}" / "results.json"
        if not path.is_file():
            return None
        shard = json.loads(path.read_text())
        if sorted(r["seed"] for r in shard) != list(range(first, first + 20)):
            raise ValueError(f"Unexpected evaluation seeds in {path}")
        for r in shard:
            if (
                r["checkpoint"] != checkpoint
                or r.get("mix") != mix
                or r["renderer"] != ("classic" if source else "filament")
                or r["resolution"] != ([320, 180] if source else [1280, 720])
                or r["hybrid"]
                or r["chunk"] != 8
                or r["seconds_budget"] != 30
            ):
                raise ValueError(f"Mismatched evaluation configuration in {path}")
        rows.extend(shard)
    if sorted(r["seed"] for r in rows) != list(range(start, start + n)):
        raise ValueError(f"Missing or duplicate {task} seeds")
    trials = []
    for r in rows:
        if r["task"] != task or r["rig"] != ("left" if r["seed"] % 2 else "right"):
            raise ValueError("Inconsistent task or camera")
        trials.append(
            dict(
                task=task,
                seed=r["seed"],
                rig=r["rig"],
                completed=r[event],
                strict=r["success"],
                exhausted=r["decode_exhausted"],
                after_success=r["decode_after_success"],
            )
        )
    return trials


def difference(rows, reference):
    """Paired success-rate difference, stratified by task and camera."""

    def groups(trials):
        split = {}
        for r in trials:
            split.setdefault((r["task"], r["rig"]), {})[r["seed"]] = int(r["completed"])
        return split

    a, b = groups(rows), groups(reference)
    if a.keys() != b.keys():
        raise ValueError("Mismatched task or camera groups")
    return bootstrap([[(a[k], b[k])] for k in sorted(a)])


def read_checkpoint(root, method, step, *, expanded=False):
    if step:
        suffix = "early" if step in EARLY_STEPS else "long"
        run = checkpoint_name(f"droid-{method}-open_microwave-50-{suffix}", step)
    else:
        run = "untuned"
    data = {task: read_task(root, run, task, expanded=expanded) for task in TASKS}
    if data["bowl"] and data["tabletop"]:
        data["pooled"] = data["bowl"] + data["tabletop"]
    return data


def collect(root, *, early=False, expanded=False):
    steps = (*EARLY_STEPS, STEPS[0]) if early else STEPS
    reference = STEPS[0] if early else REFERENCE_STEP
    summary, trials = [], []
    baseline = read_checkpoint(root, None, 0, expanded=expanded)
    if any(baseline[task] is None for task in TASKS):
        raise ValueError("Missing untuned evaluation batches")
    for method in METHODS:
        previous = read_checkpoint(root, method, reference, expanded=expanded)
        for step in (0, *steps):
            if step == 0 and summary:
                continue
            key = dict(method=method if step else "untuned", step=step)
            if step == 0:
                data = baseline
            elif step == reference:
                data = previous
            else:
                data = read_checkpoint(root, method, step, expanded=expanded)
            # The long report uses step 3,000 only for the subsequent extension.
            # Early runs compare every export to the original step-1,500 endpoint.
            compare = previous if early or step >= reference else {}
            for task, rows in data.items():
                if rows is None:
                    continue
                if task != "pooled":
                    trials.extend(dict(**key, **r) for r in rows)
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
                    strict=sum(r["strict"] for r in rows),
                    exhausted=sum(r["exhausted"] for r in rows),
                    after_success=sum(r["after_success"] for r in rows),
                )
                for label, ref in (("untuned", baseline), (str(reference), compare)):
                    values = difference(rows, ref[task]) if ref.get(task) and step else (None,) * 3
                    for field, value in zip(("delta", "lo95", "hi95"), values, strict=True):
                        stats[f"{field}_vs_{label}"] = value
                summary.append(stats)
    return summary, trials


def plot(summary, out, *, early=False):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    ticks = [0, *EARLY_STEPS, STEPS[0]] if early else [0, *STEPS]
    margin = ticks[-1] / 30
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    for ax, (task, title) in zip(axes.flat, TITLES.items(), strict=True):
        rows = [r for r in summary if r["task"] == task]
        for i, (method, color) in enumerate(
            zip(METHODS, ("#007a70", "#4556ae", "#ad5126"), strict=True)
        ):
            curve = [r for r in rows if r["method"] in ("untuned", method)]
            x, y, lo, hi = np.array(
                [[r[k] for k in ("step", "rate", "lo95", "hi95")] for r in curve]
            ).T
            x[1:] += (i - 1) * margin * 0.4
            # Step 1,500 belongs to the original run, not the replay.
            stop = -1 if early and curve[-1]["step"] == STEPS[0] else None
            ax.plot(x[:stop], y[:stop], label=LABELS[method], color=color, lw=1.8)
            ax.errorbar(
                x[1:],
                y[1:],
                yerr=np.maximum(0, [y[1:] - lo[1:], hi[1:] - y[1:]]),
                color=color,
                fmt="o",
                ms=4,
                capsize=3,
                elinewidth=1,
            )
        ax.errorbar(
            0, y[0], yerr=[[y[0] - lo[0]], [hi[0] - y[0]]], color="#273440", fmt="o", capsize=3
        )
        ax.set_title(f"{title}   ·   n = {rows[0]['n']}")
        ax.set(ylim=(-0.02, 1.02), xlim=(-margin, ticks[-1] + margin), xticks=ticks)
        if early:
            ax.axvline(1250, color="0.65", linewidth=1, linestyle="--")
            ax.set_xticks(ticks, [*map(str, ticks[:-1]), "1,500¹"])
        ax.tick_params(length=0, pad=6, labelbottom=True)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.22)
        ax.spines[:].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    label = "Fine-tuning steps"
    if early:
        label += "     ·     ¹ Original run at 1,500 steps, shown separately"
    fig.supxlabel(label, fontsize=11)
    fig.supylabel("Task success with 95% confidence intervals", fontsize=11)
    fig.tight_layout(rect=(0.015, 0.02, 1, 0.94))
    fig.savefig(out / "success.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--early",
        action="store_true",
        help="Compare replays with the original 1,500-step checkpoints",
    )
    parser.add_argument(
        "--expanded",
        action="store_true",
        help="Include retention_expand.sh batches and require 100 distinct scenes per task",
    )
    args = parser.parse_args()
    stats, records = collect(args.root, early=args.early, expanded=args.expanded)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, data in (("summary", stats), ("trials", records)):
        with (args.out / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    for row in stats:
        print(
            row["method"],
            row["step"],
            row["task"],
            f"{row['wins']}/{row['n']}",
            f"{row['rate']:.1%}",
        )
    plot(stats, args.out, early=args.early)
