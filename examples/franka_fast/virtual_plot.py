"""Show early loss changes and eventual success on two separate axes."""

import json

import matplotlib.pyplot as plt
import numpy as np
from action_nll_plot import LABELS
from action_nll_report import MICROWAVE, read
from matplotlib.ticker import PercentFormatter
from paired import mean_interval, wilson
from virtual_report import OUT, changes
from virtual_update import STEPS

COLORS = {
    "ocbench": "#04786d",
    "tamp": "#c05114",
    "datafarm": "#295caa",
    "original": "#7c43a3",
    "original_js": "#966714",
}


def plot(rows):
    primary = [
        r
        for r in rows
        if r["task"] == MICROWAVE
        and r["seed"] == "42"
        and r["step"] == "3000"
        and (r["method"] != "datafarm" or r["cohort"] == "original")
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 5))
    fig.subplots_adjust(left=0.08, right=0.965, top=0.735, bottom=0.245, wspace=0.28)
    fig.text(
        0.035, 0.91, "Do the first 50 updates predict success after 3,000?", weight="bold", size=17
    )
    fig.text(
        0.035,
        0.838,
        "Microwave opening   /   LoRA-64   /   50 demonstrations   /   Seed 42   /   95% intervals",
        color="#3b5264",
        size=11,
    )
    for ax, title, probe, outcome, n, base in [
        (axes[0], "Learning the microwave task", "synthetic", "source", 100, 0.14),
        (axes[1], "Preserving held-out placement", "toys", "pooled", 200, 0.68),
    ]:
        for j, (method, color) in enumerate(COLORS.items()):
            (r,) = [r for r in primary if r["method"] == method and r["prefix"] == "50"]
            mu, lo, hi = wilson(round(float(r[outcome]) * n), n)
            x, xl, xh = [-float(r[probe + suffix]) for suffix in ("", "_hi", "_lo")]
            ax.errorbar(
                x,
                mu,
                xerr=[[x - xl], [xh - x]],
                yerr=[[mu - lo], [hi - mu]],
                capsize=3,
                fmt=["o", "s", "D", "^", "v"][j],
                color=color,
                ms=8,
                markeredgecolor="white",
                elinewidth=1.3,
                label=LABELS[method],
            )
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_title(title, loc="left", weight="bold", size=12, pad=10)
        ax.set_xlabel(
            ("Synthetic" if probe == "synthetic" else "DROID Toys")
            + " loss reduction at step 50 (nats) →",
            labelpad=6,
        )
        ax.set_ylabel("Success at step 3,000")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.grid(alpha=0.25)
        ax.margins(0.09, 0.12)
        if ax.get_ylim()[0] < base:
            ax.axhline(base, ls="--", lw=1, color="#566678", label="Untuned")
    fig.legend(
        *axes[1].get_legend_handles_labels(),
        loc="lower center",
        ncol=6,
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(0.5, 0.02),
        columnspacing=1.6,
        handletextpad=0.45,
    )
    fig.savefig(OUT / "comparison.png", dpi=180)
    plt.close(fig)


def plot_prefixes(rows):
    """Compare the linear forecast with each human loss change, with matched seeds."""
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 5.1), sharey=True)
    fig.subplots_adjust(left=0.088, right=0.98, top=0.74, bottom=0.225, wspace=0.1)
    fig.text(0.038, 0.92, "How long does the gradient prediction hold up?", weight="bold", size=17)
    fig.text(
        0.038,
        0.84,
        "DROID Toys    /    Solid lines = measured gains (95% CI)    /    Dashed = linear forecast",
        color="#3b5264",
        size=11,
    )
    for ax, task, title in zip(
        axes,
        (MICROWAVE, "block"),
        ("Microwave opening  ·  seed 42", "Block placement  ·  two seeds  ·  purple = cuTAMP"),
        strict=True,
    ):
        for method, color in COLORS.items():
            runs = [
                r
                for r in rows
                if r["task"] == task
                and r["step"] == "3000"
                and r["method"] == method
                and r["prefix"] == "50"
                and (task != MICROWAVE or r["seed"] == "42")
                and (method != "datafarm" or r["cohort"] == "original")
            ]
            if not runs:
                continue
            data = [
                json.loads((OUT / "raw" / f"run-{int(r['index']):02}.json").read_text())
                for r in runs
            ]
            forecasts = [0.0]
            observed = [(0.0, 0.0, 0.0)]
            for step in map(str, STEPS):
                forecasts.append(-np.mean([d["updates"][step]["toys"] for d in data]))
                episode_gains = []
                for d in data:
                    gain = changes(d["probes"][step]["toys"], d["probes"]["0"]["toys"])
                    episode_gains.append([gain[k] for k in sorted(gain)])
                observed.append(mean_interval([np.mean(episode_gains, axis=0)]))
            mu, lo, hi = np.asarray(observed).T
            ax.plot([0, *STEPS], forecasts, ls="--", color=color, lw=1.25, alpha=0.8)
            ax.errorbar(
                [0, *STEPS],
                mu,
                yerr=[mu - lo, hi - mu],
                marker="o",
                capsize=3,
                color=color,
                ms=4,
                lw=1.7,
                label=LABELS[method] if task == MICROWAVE else None,
            )
        ax.set_title(title, loc="left", weight="bold", size=12, pad=9)
        ax.set_xlabel("LoRA updates")
        ax.set_xticks([0, *STEPS])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Human loss reduction (nats per token)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.02),
    )
    fig.savefig(OUT / "prefixes.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    rows = read(OUT / "results.csv")
    plot(rows)
    plot_prefixes(rows)
