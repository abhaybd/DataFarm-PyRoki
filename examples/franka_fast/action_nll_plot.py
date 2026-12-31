"""Compare offline scores with both outcomes at a fixed adaptation budget."""

import matplotlib.pyplot as plt
import numpy as np
from action_nll_report import MICROWAVE, OUT, read
from matplotlib.ticker import PercentFormatter
from paired import wilson

LABELS = {
    "original": "Upstream · pose",
    "original_js": "Upstream · joint",
    "datafarm": "JAX port",
    "ocbench": "OCBench",
    "tamp": "Raw TAMP",
}


def plot(rows):
    samples = [
        r
        for r in rows
        if r["task"] == MICROWAVE
        and r["scope"] == "all"
        and r["training_seed"] == "42"
        and (r["method"] != "datafarm" or r["cohort"] == "original")
    ]
    order = sorted([r for r in samples if r["step"] == "3000"], key=lambda r: float(r["token"]))
    if len(order) != len(LABELS):
        raise ValueError("Expected all five microwave baselines")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), sharey=True)
    fig.subplots_adjust(left=0.185, right=0.97, bottom=0.21, top=0.73, wspace=0.22)
    fig.text(
        0.031,
        0.905,
        "Does a more likely demonstration lead to a better policy?",
        weight="bold",
        fontsize=17,
    )
    fig.text(
        0.031,
        0.83,
        "Microwave fine-tuning   /   50 demos per generator   /   LoRA-64   /   Seed 42",
        color="#3b5264",
        fontsize=11,
    )
    y = -np.arange(len(order))
    for ax, label in zip(
        axes,
        ("Action NLL · nats/token ↓", "Microwave success ↑", "Held-out placement ↑"),
        strict=True,
    ):
        ax.set_title(label, fontsize=12, weight="bold", loc="left", pad=9)
        ax.set_yticks(y, [LABELS[r["method"]] for r in order])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="x", alpha=0.25)
        ax.set_ylim(y[-1] - 0.5, 0.5)

    def draw(ax, points, offset, color):
        mu, low, high = np.array(points).T
        ax.errorbar(
            mu,
            y + offset,
            xerr=[mu - low, high - mu],
            fmt="o",
            ms=6,
            capsize=3,
            lw=1.6,
            color=color,
        )

    draw(
        axes[0],
        [[float(r[k]) for k in ("token", "token_lo", "token_hi")] for r in order],
        0,
        "#08786f",
    )
    for ax, metric, n, base in [(axes[1], "source", 100, 0.14), (axes[2], "pooled", 200, 0.68)]:
        ax.axvline(base, color="#65707c", ls="--", lw=1.3)
        for step, offset, color in [("750", 0.13, "#c25314"), ("3000", -0.13, "#175e9d")]:
            lookup = {r["method"]: float(r[metric]) for r in samples if r["step"] == step}
            draw(ax, [wilson(round(lookup[r["method"]] * n), n) for r in order], offset, color)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set_xlim(0.06, 1.01)
    axes[2].set_xlim(0.48, 0.84)
    fig.text(0.03, 0.05, "95% intervals", color="#44576c")
    fig.text(0.27, 0.05, "●   Frozen DROID", color="#08786f")
    fig.text(0.46, 0.05, "●   750 steps", color="#c25314")
    fig.text(0.62, 0.05, "●   3,000 steps", color="#175e9d")
    fig.text(0.8, 0.05, "– –   Untuned success", color="#65707c")
    fig.savefig(OUT / "comparison.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    plot(read(OUT / "results.csv"))
