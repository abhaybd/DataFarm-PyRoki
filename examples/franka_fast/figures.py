"""Publication figures and a PDF report from the complete matched policy table."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from study import BUDGETS, METHODS, PROMPTS

NAMES = ("OCBench-style", "DATAFARM", "Raw TAMP")
COLORS = ("#b95319", "#00796e", "#5156b9")
MARKERS = ("o", "s", "^")
TASKS = ("Pooled", "Block on disc", "Brick in bowl", "Open drawer", "Open microwave", "Hang mug")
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


def values(rows, field):
    result = np.empty((2, 3, 5, 4))
    for i, scope in enumerate(("single", "all")):
        for j, method in enumerate(METHODS):
            for k, task in enumerate(PROMPTS):
                for b, budget in enumerate(BUDGETS):
                    result[i, j, k, b] = float(
                        rows[method, task if i == 0 else scope, task, budget][field]
                    )
    return result


def heading(fig, title, subtitle):
    fig.text(0.055, 0.935, title, size=21, weight="bold")
    fig.text(0.055, 0.88, subtitle, size=12, color=MUTED)
    handles = [
        Line2D([0], [0], label=name, marker=marker, linewidth=2, markersize=7, color=color)
        for name, marker, color in zip(NAMES, MARKERS, COLORS, strict=True)
    ]
    fig.legend(
        handles=handles,
        ncol=3,
        loc="upper right",
        bbox_to_anchor=(0.965, 0.975),
        fontsize=11,
        frameon=False,
        columnspacing=1.4,
    )


def lines(metrics, title, subtitle, footer):
    fig, axes = plt.subplots(len(metrics), 2, figsize=(14, 9))
    heading(fig, title, subtitle)
    fig.subplots_adjust(left=0.075, right=0.955, bottom=0.14, top=0.78, hspace=0.52, wspace=0.19)
    for i, (label, data, percent) in enumerate(metrics):
        for j in range(2):
            ax = axes[i, j]
            ax.set_title(f"{LABELS[j]}   /   {label}", fontsize=13, pad=11)
            ax.set_xticks(range(4), BUDGETS)
            ax.set_xlim(-0.2, 3.28)
            if percent:
                ax.set_ylim(-4, 104)
                ax.set_yticks([0, 25, 50, 75, 100], [f"{x}%" for x in (0, 25, 50, 75, 100)])
            else:
                diff = max(0.1, np.ptp(data) * 0.18)
                ax.set_ylim(np.min(data) - diff, np.max(data) + diff)
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", color="#dce4e9", linewidth=0.8)
            ax.tick_params(length=0, pad=6, labelsize=11)
            for m, ys in enumerate(data[j]):
                ax.plot(
                    np.arange(4) + (m - 1) * 0.035,
                    ys,
                    marker=MARKERS[m],
                    color=COLORS[m],
                    linewidth=2.2,
                    markersize=7,
                )
            if i == len(metrics) - 1:
                ax.set_xlabel("Demonstrations per task", labelpad=9)
    fig.text(0.055, 0.036, footer, fontsize=10.5, color=MUTED)
    return fig


def heatmaps(data, title, subtitle, footer, percent):
    fig, axes = plt.subplots(1, 2, figsize=(14, 10))
    heading(fig, title, subtitle)
    fig.subplots_adjust(left=0.221, bottom=0.12, top=0.78, right=0.97, wspace=0.26)
    minval, maxval = (0, 100) if percent else (data.min(), data.max())
    palette = plt.get_cmap("Blues" if percent else "Purples_r")
    for i, ax in enumerate(axes):
        ax.set_title(LABELS[i], fontsize=14, pad=17)
        ax.set_xlim(-0.55, 3.55)
        ax.set_ylim(17.55, -0.5)
        ax.set_xticks(range(4), BUDGETS)
        ax.xaxis.tick_top()
        ax.tick_params(length=0, labelsize=11, pad=5)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        for t, task in enumerate(TASKS):
            if i == 0:
                ax.text(-1.59, t * 3 + 1, task, va="center", ha="right", fontsize=11, weight="bold")
            for m in range(3):
                y = t * 3 + m
                ax.text(
                    -0.58,
                    y,
                    ("OCBench", "DATAFARM", "TAMP")[m],
                    va="center",
                    ha="right",
                    fontsize=10,
                    color=COLORS[m],
                    weight="bold",
                )
                for b in range(4):
                    value = data[i, m, t, b]
                    norm = (value - minval) / max(1e-9, maxval - minval)
                    rgba = palette(0.05 + norm * 0.9)
                    ax.add_patch(plt.Rectangle((b - 0.495, y - 0.47), 0.99, 0.94, color=rgba, lw=0))
                    color = INK if np.dot(rgba[:3], [0.213, 0.715, 0.072]) > 0.56 else "white"
                    ax.text(
                        b,
                        y,
                        f"{value:.0f}%" if percent else f"{value:.2f}",
                        va="center",
                        ha="center",
                        color=color,
                        fontsize=11,
                        weight="bold" if t == 0 else "normal",
                    )
            ax.axhline(t * 3 + 2.5, color="white", linewidth=5)
    fig.text(0.055, 0.047, footer, fontsize=10.5, color=MUTED)
    return fig


def make(root):
    with (root / "policy.csv").open() as f:
        records = list(csv.DictReader(f))
    rows = {(r["method"], r["training"], r["task"], int(r["budget"])): r for r in records}
    if len(rows) != 120 or len(records) != 120:
        raise ValueError("Run report.py on all 120 cells before plotting")
    directory = root / "figures"
    directory.mkdir(exist_ok=True)

    def pooled(field):
        return values(rows, field).mean(axis=2)

    def with_mean(field):
        data = values(rows, field)
        return np.concatenate((data.mean(axis=2, keepdims=True), data), axis=2)

    budgets = "Columns show 10, 25, 50 and 100 demonstrations per task."
    n = [int(rows["ocbench", t, t, 10]["human_episodes"]) for t in PROMPTS]
    base = pooled("toys_before").mean()
    figures = {
        "overview": lines(
            [
                ("Task success", 100 * pooled("success"), True),
                ("DROID Toys loss", pooled("toys_after"), False),
            ],
            "Franka policy performance",
            "π₀-FAST   /   72 full fine-tunes   /   2,400 simulated trials   /   31 human episodes",
            "Higher success and lower human loss are better. Loss is in nats per target token. "
            f"Base loss was {base:.2f}. Markers are offset for visibility.",
        ),
        "success": heatmaps(
            100 * with_mean("success"),
            "Closed-loop success",
            f"{budgets} Darker cells indicate more successes.",
            "20 trials per task, 100 pooled. The same 20 seeds are used across policies. "
            "Each configuration uses one training seed.",
            True,
        ),
        "human": heatmaps(
            with_mean("human_after"),
            "Human action prediction",
            f"{budgets} Darker cells indicate lower DROID loss.",
            "Nats per token. Equal task weights. Human episodes in row order  ·  "
            + "  /  ".join(map(str, n)),
            False,
        ),
        "decoding": lines(
            [
                ("Trials exhausting retries", 5 * pooled("exhausted"), True),
                ("Goal reached", 100 * pooled("goal"), True),
            ],
            "FAST decoding and task goals",
            "Up to three resamples after a malformed chunk. Each point covers 100 trials.",
            "Goal rate uses object state alone. Success also requires valid decoding and motion.",
        ),
    }
    with PdfPages(directory / "franka-fast.pdf") as pdf:
        for name, fig in figures.items():
            fig.savefig(directory / f"{name}.png", dpi=160)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("work/policies"))
    make(p.parse_args().root)
