"""Compare the intact OCBench adapter to each omission on paired DROID scenes."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from _ocbench import ABLATIONS
from paired import mean_interval, wilson
from retention_long_report import TASKS, read_task

SEEDS = (42, 43)
SOURCE = "open_microwave"
VARIANTS = ("intact", *ABLATIONS)
LABELS = {
    "flip": "Random jaw flip",
    "yaw": "Grasp yaw noise",
    "tilt": "Grasp tilt noise",
    "drift": "Wrist drift during pull",
    "offset": "Lateral approach offsets",
    "depth": "Variable approach depth",
    "spacing": "Hinge spacing noise",
    "noise": "Pull waypoint noise",
    "arc": "Hinge arc",
    "jitter": "Waypoint time jitter",
    "release": "Variable release time",
    "linear": "Cubic position spline",
    "ease": "Wrist and grip easing",
    "stops": "Stops at contact",
    "gate": "Tracking gates",
    "speed": "Translation time floor",
    "rotation": "Wrist rotation time floor",
    "return": "Return home",
}


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_run(root, variant, seed, step, scenes, *, task=SOURCE):
    suffix = "" if seed == 42 else f"-s{seed}"
    run = f"droid-{variant}-{task}-50{suffix}-lora64-step{step}"
    path = root / "runs" / run
    manifest = json.loads((path / "manifest.json").read_text())
    expected = dict(
        run=run,
        seed=seed,
        steps=step,
        initialization="pi0_fast_droid",
        batch=8,
        lora_rank=64,
        lora_alpha=64,
        seeds={task: scenes},
        schedule="warmup_constant",
        warmup_steps=150,
        constant_lr=1e-5,
        initial_lr=1e-7,
        protocol="droid",
    )
    if not (path / "complete").exists() or any(manifest[k] != v for k, v in expected.items()):
        raise ValueError(f"Unexpected training settings for {run}")
    return run


def collect(root, scenes):
    trials, rates = [], []
    for step in (750, 3000):
        for variant in VARIANTS:
            for seed in SEEDS:
                run = check_run(root, variant, seed, step, scenes)
                key = dict(step=step, variant=variant, training_seed=seed)
                parts = {}
                for task in TASKS if step == 3000 else [SOURCE]:
                    rows = read_task(root, run, task, expanded=True)
                    if rows is None:
                        raise ValueError(f"Missing trials for {run} {task}")
                    trials.extend(dict(**key, **r) for r in rows)
                    parts[task] = rows
                if step == 3000:
                    parts["pooled"] = parts["bowl"] + parts["tabletop"]
                for task, rows in parts.items():
                    wins = sum(r["completed"] for r in rows)
                    rate, lo, hi = wilson(wins, len(rows))
                    rates.append(
                        dict(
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
                    )
    return trials, rates


def swap_pvalue(delta):
    """Exact two-sided sign test of the sum, swapping both runs together by scene."""
    # Values are the sum of two paired binary differences. Convolving weighted
    # coin flips keeps the randomization distribution on an integer grid.
    weights = np.abs(delta)
    distribution = np.ones(1)
    for size in weights[weights > 0]:
        distribution = 0.5 * (
            np.pad(distribution, (0, 2 * size)) + np.pad(distribution, (2 * size, 0))
        )
    support = np.arange(len(distribution)) - weights.sum()
    return min(1.0, distribution[np.abs(support) >= abs(delta.sum())].sum())


def compare(control, removed):
    """Keep both training seeds together and resample scenes within task and rig."""
    keys = sorted(control)
    if not keys or keys != sorted(removed):
        raise ValueError("Unmatched evaluation scenes")
    groups = {}
    deltas = []
    for key in keys:
        if set(control[key]) != set(SEEDS) or set(removed[key]) != set(SEEDS):
            raise ValueError("Missing training replicate")
        pair = [control[key][s] - removed[key][s] for s in SEEDS]
        groups.setdefault(key[:2], []).append(np.mean(pair))
        deltas.append(pair)
    if len(set(map(len, groups.values()))) != 1:
        raise ValueError("Unbalanced camera groups")
    value, lo, hi = mean_interval(list(groups.values()))
    by_seed = np.asarray(deltas, dtype=int)
    return dict(
        contribution=value,
        lo95=lo,
        hi95=hi,
        seed42=by_seed[:, 0].mean(),
        seed43=by_seed[:, 1].mean(),
        p=swap_pvalue(by_seed.sum(axis=1)),
        holm=None,
    )


def correct(rows):
    """Holm familywise correction across the two primary outcomes and all switches."""
    family = sorted(
        [r for r in rows if r["step"] == 3000 and r["task"] in (SOURCE, "pooled")],
        key=lambda r: r["p"],
    )
    adjusted = 0
    for i, r in enumerate(family):
        adjusted = max(adjusted, min(1, (len(family) - i) * r["p"]))
        r["holm"] = adjusted


def effects(trials):
    cells = {}
    for row in trials:
        key = row["task"], row["rig"], row["seed"]
        for task in [SOURCE] if row["task"] == SOURCE else [row["task"], "pooled"]:
            cell = cells.setdefault((row["step"], task, row["variant"]), {})
            values = cell.setdefault(key, {})
            if row["training_seed"] in values:
                raise ValueError("Duplicate trial")
            values[row["training_seed"]] = int(row["completed"])
    rows = []
    for (step, task, variant), data in cells.items():
        if variant == "intact":
            continue
        control = cells[step, task, "intact"]
        rows.append(
            dict(
                step=step,
                task=task,
                variant=variant,
                intact_rate=np.mean([v for pair in control.values() for v in pair.values()]),
                removed_rate=np.mean([v for pair in data.values() for v in pair.values()]),
                **compare(control, data),
            )
        )
    correct(rows)
    return rows


def screen_summary(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    summary = []
    for variant in VARIANTS:
        attempts = [r for r in rows if r["variant"] == variant]
        selected = sorted([r for r in attempts if r["index"]], key=lambda r: int(r["index"]))
        if [int(r["index"]) for r in selected] != list(range(50)):
            raise ValueError("Missing training demonstration")
        seeds = [int(r["seed"]) for r in selected]
        if variant == "intact":
            scenes = seeds
        if scenes != seeds or any(r["physical"] != "True" for r in selected):
            raise ValueError("Mismatched demonstrations")
        summary.append(
            dict(
                variant=variant,
                attempts=len(attempts),
                strict50=sum(r["passed_50hz"] == "True" for r in attempts),
                strict_both=sum(r["passed_both"] == "True" for r in attempts),
                physical_both=sum(r["physical"] == "True" for r in attempts),
                selected_strict=sum(r["passed_both"] == "True" for r in selected),
                selected_changed=sum(r["changed"] == "True" for r in selected),
                selected_waits=sum(int(r["waits"]) for r in selected),
                selected_seconds=np.mean([float(r["seconds"]) for r in selected]),
            )
        )
    return scenes, summary


def plot(rows, out):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    lookup = {(r["step"], r["task"], r["variant"]): r for r in rows}
    order = sorted(ABLATIONS, key=lambda v: -lookup[3000, "pooled", v]["contribution"])
    panels = [
        (
            "contributions",
            "Contributions after 3,000 updates",
            [(3000, SOURCE, "Microwave opening"), (3000, "pooled", "Both placements")],
        ),
        (
            "placements",
            "Transfer to the two placement tasks",
            [(3000, "bowl", "Brick into bowl"), (3000, "tabletop", "Tall block into bowl")],
        ),
        (
            "microwave",
            "Microwave opening through training",
            [(750, SOURCE, "750 updates"), (3000, SOURCE, "3,000 updates")],
        ),
    ]
    ink = "#152e40"
    for filename, title, pair in panels:
        fig, axes = plt.subplots(1, 2, figsize=(11, 8.8), sharey=True)
        fig.subplots_adjust(left=0.24, right=0.945, wspace=0.25, bottom=0.112, top=0.83)
        fig.text(0.035, 0.95, title, fontsize=18, color=ink, weight="bold")
        fig.text(
            0.035,
            0.91,
            "Intact minus ablated success, in percentage points. "
            "Positive values favor keeping the heuristic.",
            fontsize=11,
            color=ink,
        )
        for j, (ax, (step, task, label)) in enumerate(zip(axes, pair, strict=True)):
            data = [lookup[step, task, v] for v in order]
            color = ("#08776e", "#3559a6")[j]
            ax.set_title(
                f"{label}   ·   intact {data[0]['intact_rate']:.2%}",
                color=color,
                weight="bold",
                fontsize=11,
                pad=12,
            )
            ax.set_yticks(range(len(data)), [LABELS[v] for v in order])
            ax.set_ylim(len(data) - 0.5, -0.5)
            ax.spines[:].set_visible(False)
            ax.tick_params(axis="both", length=0, pad=7, labelcolor=ink)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#dfe5eb", linewidth=0.7)
            ax.axvline(0, color="#627280", lw=1.1)
            ax.xaxis.set_major_locator(MaxNLocator(6))
            for i, r in enumerate(data):
                if i % 2 == 0:
                    ax.axhspan(i - 0.5, i + 0.5, facecolor="#f4f7fa", zorder=-2)
                effect = 100 * r["contribution"]
                ax.hlines(i, 100 * r["lo95"], 100 * r["hi95"], lw=2, color=color)
                for shift, key in [(-0.14, "seed42"), (0.14, "seed43")]:
                    ax.scatter(100 * r[key], i + shift, marker="|", s=36, color="#87929f", lw=1.4)
                ax.scatter(effect, i, s=43, color=color, edgecolor="white", linewidth=0.7, zorder=4)
                value = f"{effect:+.2f}".rstrip("0").rstrip(".") if abs(effect) > 1e-6 else "0"
                ax.text(
                    1.025,
                    i,
                    value,
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    fontsize=9,
                    color=ink,
                    weight="bold" if (r["holm"] is not None and r["holm"] < 0.05) else "normal",
                )
        fig.text(
            0.035,
            0.035,
            "Dots show the two-run mean. Lines show paired 95% scene intervals. "
            "Gray ticks show individual training runs.",
            fontsize=10,
            color=ink,
        )
        fig.savefig(out / f"{filename}.png", dpi=170)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("work/ablate/experiment"))
    p.add_argument("--screen", type=Path, default=Path("work/ablate/selected/screen.csv"))
    p.add_argument("--out", type=Path, default=Path("docs/results/franka_retention/ablation"))
    args = p.parse_args()
    scenes, screen = screen_summary(args.screen)
    trials, rates = collect(args.root, scenes)
    comparisons = effects(trials)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.screen.resolve() != (args.out / "screen.csv").resolve():
        shutil.copyfile(args.screen, args.out / "screen.csv")
    for name, data in [
        ("generation", screen),
        ("trials", trials),
        ("rates", rates),
        ("effects", comparisons),
    ]:
        write(args.out / f"{name}.csv", data)
    plot(comparisons, args.out)
