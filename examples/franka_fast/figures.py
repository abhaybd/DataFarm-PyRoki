"""Publication figures and a PDF report from the complete matched policy table."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from study import BUDGETS, FAITHFUL_LABELS, METHODS, PROMPTS, TIMING_METHODS, initialization

STYLES = {
    "ocbench": ("OCBench-style", "#b95319", "o"),
    "datafarm": ("DATAFARM", "#00796e", "s"),
    "tamp": ("Raw TAMP", "#5156b9", "^"),
    "datafarm_tiptop": ("TiPToP", "#ad3976", "o"),
}
TASKS = ("Block on disc", "Brick in bowl", "Open drawer", "Open microwave", "Hang mug")
INK = "#192e40"
MUTED = "#485e6c"
LABELS = ("Single task", "Multitask")
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "pdf.fonttype": 42,
    }
)


def methods_for(rows):
    return TIMING_METHODS if any(key[0] == "datafarm_tiptop" for key in rows) else METHODS


def values(rows, field):
    methods = methods_for(rows)
    result = np.empty((2, len(methods), 5, 4))
    for i, scope in enumerate(("single", "all")):
        for j, method in enumerate(methods):
            for k, task in enumerate(PROMPTS):
                for b, budget in enumerate(BUDGETS):
                    result[i, j, k, b] = float(
                        rows[method, task if i == 0 else scope, task, budget][field]
                    )
    return result


def read_intervals(root, methods, *, difference=None):
    name = "paired.csv" if difference else "intervals.csv"
    points = {}
    with (root / name).open() as f:
        for r in csv.DictReader(f):
            if difference:
                if r["training"] == "both":
                    continue
                task, field = "pooled", "a_minus_b"
                if difference == "timing":
                    if (r["method_a"], r["method_b"]) != TIMING_METHODS or r["init_a"] != r[
                        "init_b"
                    ]:
                        continue
                    method = r["init_a"]
                else:
                    if (r["init_a"], r["init_b"]) != ("pi0_fast_droid", "pi0_fast_base"):
                        continue
                    if r["method_a"] != r["method_b"]:
                        continue
                    method = r["method_a"]
            else:
                if r["initialization"] != initialization(root):
                    raise ValueError("Intervals and initialization do not match")
                method, task, field = r["method"], r["task"], "estimate"
            key = r["metric"], task, r["training"], method, int(r["budget"])
            point = np.array([float(r[k]) for k in (field, "lo95", "hi95")])
            if key in points or not np.isfinite(point).all() or point[1] > point[2]:
                raise ValueError(f"Invalid interval for {key}")
            points[key] = point

    def series(metric, expected, task="pooled"):
        result = np.array(
            [
                [[points[metric, task, scope, m, b] for b in BUDGETS] for m in methods]
                for scope in ("single", "all")
            ]
        )
        if not np.allclose(result[..., 0], expected, atol=1e-10, rtol=0):
            raise ValueError(f"Stale intervals for {metric}, {task}. Rerun paired.py.")
        return result

    return series


def heading(fig, title, subtitle, styles):
    fig.text(0.055, 0.935, title, size=21, weight="bold")
    fig.text(0.055, 0.88, subtitle, size=12, color=MUTED)
    handles = [
        Line2D([0], [0], label=name, marker=marker, linewidth=2, markersize=7, color=color)
        for name, color, marker in styles
    ]
    fig.legend(
        handles=handles,
        ncol=len(styles),
        loc="upper right",
        bbox_to_anchor=(0.965, 0.975),
        fontsize=11,
        frameon=False,
        columnspacing=1.4,
    )


def lines(metrics, title, subtitle, footer, ci="Task-stratified bootstrap", *, styles=None):
    fig, axes = plt.subplots(len(metrics), 2, figsize=(14, 9))
    n = metrics[0][1].shape[1]
    if styles is None and n == len(TIMING_METHODS):
        styles = [("Modified", *STYLES["datafarm"][1:]), STYLES["datafarm_tiptop"]]
        subtitle = "DATAFARM   /   " + subtitle
    elif styles is None:
        styles = [STYLES[m] for m in METHODS]
    heading(fig, title, subtitle, styles)
    fig.subplots_adjust(left=0.075, right=0.955, bottom=0.14, top=0.78, hspace=0.52, wspace=0.19)
    for i, (label, points, percent) in enumerate(metrics):
        for j in range(2):
            ax = axes[i, j]
            ax.set_title(f"{LABELS[j]}   /   {label}", fontsize=13, pad=11)
            ax.set_xticks(range(4), BUDGETS)
            ax.set_xlim(-0.2, 3.28)
            if percent:
                ax.set_ylim(-4, 104)
                ax.set_yticks([0, 25, 50, 75, 100], [f"{x}%" for x in (0, 25, 50, 75, 100)])
            else:
                diff = max(0.1, np.ptp(points) * 0.10)
                ax.set_ylim(np.min(points) - diff, np.max(points) + diff)
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", color="#dce4e9", linewidth=0.8)
            ax.tick_params(length=0, pad=6, labelsize=11)
            for m, series in enumerate(points[j]):
                ys, lo, hi = series.T
                ax.errorbar(
                    np.arange(4) + (m - (n - 1) / 2) * 0.09,
                    ys,
                    yerr=np.maximum(0, [ys - lo, hi - ys]),
                    capsize=3.6,
                    elinewidth=1.25,
                    capthick=1.25,
                    marker=styles[m][2],
                    color=styles[m][1],
                    linewidth=2.2,
                    markersize=4.5,
                )
            if i == len(metrics) - 1:
                ax.set_xlabel("Demonstrations per task", labelpad=9)
    fig.text(0.055, 0.044, footer, fontsize=10.5, color=MUTED)
    fig.text(
        0.055,
        0.018,
        f"Pointwise 95% CIs   /   {ci}   /   One training seed",
        fontsize=10.5,
        color=MUTED,
    )
    return fig


def load(root):
    with (root / "policy.csv").open() as f:
        records = list(csv.DictReader(f))
    rows = {(r["method"], r["training"], r["task"], int(r["budget"])): r for r in records}
    expected = len(methods_for(rows)) * len(PROMPTS) * len(BUDGETS) * 2
    if len(rows) != expected or len(records) != expected:
        raise ValueError(f"Run report.py on all {expected} cells before plotting")
    if {r["initialization"] for r in records} != {initialization(root)}:
        raise ValueError("Expected one initialization per result folder")
    return rows


def make(root):
    rows = load(root)
    methods = methods_for(rows)
    series = read_intervals(root, methods)
    init = initialization(root).split("_")[-1].upper()
    directory = root / "figures"
    directory.mkdir(exist_ok=True)

    def pooled(field):
        return values(rows, field).mean(axis=2)

    n = [int(rows[methods[0], t, t, 10]["human_episodes"]) for t in PROMPTS]
    footer = (
        "Higher success and lower human loss are better. Loss is in nats per target token. "
        "Markers are offset to show ties."
    )
    sim = values(rows, "success")
    loss = values(rows, "human_after")
    before = values(rows, "human_before")
    if not np.allclose(before, before[0, 0, :, 0, None]):
        raise ValueError("Untuned loss varies across policies")
    figures = {
        "overview": lines(
            [
                ("Task success", 100 * series("success", sim.mean(axis=2)), True),
                ("DROID action loss", series("human_after", loss.mean(axis=2)), False),
            ],
            f"Five-task average   /   {init}",
            f"π₀-FAST   /   {len(methods) * 24} fine-tunes   /   {len(rows) * 20:,} trials   /   "
            f"{sum(n)} related DROID episodes   /   Untuned loss {before.mean():.2f}",
            footer,
        )
    }
    for i, (task, label) in enumerate(zip(PROMPTS, TASKS, strict=True)):
        figures[task] = lines(
            [
                ("Task success", 100 * series("success", sim[:, :, i], task), True),
                ("DROID action loss", series("human_after", loss[:, :, i], task), False),
            ],
            f"{label}   /   {init}",
            f"20 matched simulation trials per point   /   {n[i]} related DROID episodes"
            f"   /   Untuned loss {before[0, 0, i, 0]:.2f}",
            footer,
            "Wilson for success, episode bootstrap for loss",
        )
    figures["decoding"] = lines(
        [
            (
                "Trials exhausting retries",
                100 * series("exhausted", pooled("exhausted") / 20),
                True,
            ),
            ("Goal reached", 100 * series("goal", pooled("goal")), True),
        ],
        f"Decoding and task goals   /   {init}",
        "Up to three resamples after a malformed chunk. Each point covers 100 trials.",
        "Goal rate uses object state alone. Success also requires valid decoding and motion.",
    )
    figures["transfer"] = lines(
        [
            ("DROID Toys loss", series("toys_after", pooled("toys_after")), False),
            ("Resamples per trial", series("resamples", pooled("resamples") / 20), False),
        ],
        f"Transfer and resampling   /   {init}",
        "31 DROID Toys episodes   /   16 windows per episode   /   "
        f"Untuned loss {pooled('toys_before').mean():.2f} nats per token",
        "All models use the same picking and bowl probe. Single-task results average "
        "the five independently trained policies.",
        "Bootstrap by shared Toys episode or by trial within task",
    )
    with PdfPages(directory / "franka-fast.pdf") as pdf:
        for name, fig in figures.items():
            fig.savefig(directory / f"{name}.png", dpi=160)
            pdf.savefig(fig)
            plt.close(fig)
    return figures


def save_difference(fig, path):
    for ax in fig.axes:
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(0, lo), max(0, hi))
        ax.axhline(0, color=INK, alpha=0.6, zorder=0, linewidth=1)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return fig


def compare_timing(root, other):
    """Plot modified minus upstream on identical evaluation seeds and human episodes."""
    tables = [load(root), load(other)]
    series = read_intervals(
        root, [initialization(root), initialization(other)], difference="timing"
    )

    def change(metric):
        deltas = []
        for table in tables:
            scores = values(table, metric).mean(axis=2)
            deltas.append(scores[:, 0] - scores[:, 1])
        return series(metric, np.stack(deltas, axis=1))

    fig = lines(
        [
            ("DROID action loss change", change("human_after"), False),
            ("Success change, pp", 100 * change("success"), False),
        ],
        "Modified minus TiPToP retiming",
        "DATAFARM   /   Five-task average   /   97 human episodes and 100 simulation scenes",
        "Lower loss (nats per token) and higher success (percentage points) favor our changes.",
        "Paired bootstrap within task",
        styles=[("Base init", "#5156b9", "s"), ("DROID init", "#b95319", "o")],
    )
    return save_difference(fig, root / "figures/timing.png")


def compare(root, other):
    """Plot the matched initialization effect for each budget and scope."""
    base, droid = load(root), load(other)
    if (initialization(root), initialization(other)) != ("pi0_fast_base", "pi0_fast_droid"):
        raise ValueError("Supply base then DROID")
    for key in base:
        if base[key]["human_episodes"] != droid[key]["human_episodes"]:
            raise ValueError("Human probes do not match")

    series = read_intervals(root, methods_for(base), difference="initialization")

    def change(metric):
        return series(metric, (values(droid, metric) - values(base, metric)).mean(axis=2))

    fig = lines(
        [
            ("Success change, pp", 100 * change("success"), False),
            ("Human loss change", change("human_after"), False),
        ],
        "DROID minus base initialization",
        "Each difference compares identical demonstration sets and evaluation episodes.",
        "Positive success differences and negative loss differences favor DROID initialization. "
        "Loss is in nats per target token.",
        "Paired bootstrap within task",
    )
    return save_difference(fig, root / "figures/initialization.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("work/policies"))
    p.add_argument("--droid", type=Path)
    p.add_argument(
        "--faithful", action="store_true", help="Label the DATAFARM rerun and archived TAMP control"
    )
    args = p.parse_args()
    if args.faithful:
        if methods_for(load(args.root)) != METHODS:
            p.error("--faithful requires the three-generator comparison")
        for key, label in FAITHFUL_LABELS.items():
            STYLES[key] = (label, *STYLES[key][1:])
    base = make(args.root)
    if args.droid:
        droid = make(args.droid)
        effect = compare(args.root, args.droid)
        with PdfPages(args.root / "figures/franka-fast-comparison.pdf") as pdf:
            if methods_for(load(args.root)) == TIMING_METHODS:
                pdf.savefig(compare_timing(args.root, args.droid))
            for name in base:
                pdf.savefig(base[name])
                pdf.savefig(droid[name])
                if name == "overview":
                    pdf.savefig(effect)
