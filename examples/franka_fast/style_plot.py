"""Visualize typical windows alongside the model's mean costs and 95% intervals."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from style_rank import OUT, read

LABELS = {
    "original_js": "Upstream · joint",
    "original": "Upstream · pose",
    "datafarm": "JAX port",
    "ocbench": "OCBench",
    "tamp": "Raw TAMP",
}


def plot(rows):
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11, 6.4),
        sharex="col",
        sharey="row",
        gridspec_kw={"height_ratios": [5, 2], "width_ratios": [1.45, 1]},
    )
    fig.subplots_adjust(left=0.2, right=0.96, top=0.77, bottom=0.15, hspace=0.45, wspace=0.19)
    fig.text(0.035, 0.92, "How close are the demonstrations to DROID?", weight="bold", fontsize=18)
    fig.text(
        0.035,
        0.86,
        "Lower scores are closer. Rows follow the mean motion ranking within each task.",
        color="#44576c",
        fontsize=11,
    )
    for i, task in enumerate(("open_microwave", "block")):
        matches = [r for r in rows if r["cohort"] == "droid" and r["task"] == task]
        order = [r["method"] for r in matches if r["metric"] == "motion"]
        names = dict(LABELS)
        if i:
            names["original"] = "Upstream · cuTAMP"
        for j, metric in enumerate(["motion", "posture"]):
            ax = axes[i, j]
            data = {r["method"]: r for r in matches if r["metric"] == metric}
            y = -np.arange(len(order))
            mean, lo, hi, median = np.array(
                [
                    [float(data[m][k]) for m in order]
                    for k in ("mean", "lo95", "hi95", "median_window")
                ]
            )
            ax.errorbar(
                mean,
                y + 0.08,
                xerr=[mean - lo, hi - mean],
                fmt="o",
                color="#12609b",
                capsize=4,
                ms=6,
            )
            ax.scatter(median, y - 0.12, color="#c45621", marker="D", s=28)
            ax.set_yticks(y, [names[m] for m in order])
            ax.set_ylim(y[-1] - 0.5, 0.5)
            ax.grid(axis="x", alpha=0.24)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=5, labelbottom=True)
            if not j:
                ax.set_xscale("log")
                ax.set_xticks([2, 4, 10, 20, 50, 100, 200, 400], [2, 4, 10, 20, 50, 100, 200, 400])
                ax.minorticks_off()
                ax.set_xlim(1.7, 550)
                ax.text(
                    -0.39,
                    1.045 if not i else 1.12,
                    "Microwave" if not i else "Block",
                    transform=ax.transAxes,
                    fontweight="bold",
                    fontsize=12,
                )
            else:
                ax.set_xlim(1, 6)
            if i == 0:
                ax.set_title(
                    "Motion distance D²  ·  log scale"
                    if not j
                    else "Posture NLL  ·  nats per frame",
                    fontsize=12,
                    loc="left",
                    pad=10,
                    fontweight="bold",
                )
    fig.legend(
        handles=[
            Line2D([], [], color="#12609b", marker="o", label="Mean and 95% scene bootstrap CI"),
            Line2D([], [], color="#c45621", marker="D", ls="none", label="Median window"),
        ],
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(0.185, 0.005),
        frameon=False,
    )
    fig.savefig(OUT / "style.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot(read(OUT / "rankings.csv"))
