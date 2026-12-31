"""Inspect distribution overlap and paired differences before policy training."""

import argparse
from collections import defaultdict
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
from action_nll_report import read, write
from paired import mean_interval
from selection import OUT
from selection_data import TASKS

ORDER = ("low", "median", "high", "random", "motion", "robust")
NAMES = ("Low NLL", "Median NLL", "High NLL", "Random", "DATAFARM D²", "Robust + low")
COLORS = ("#027d73", "#3c659f", "#c65216", "#555966", "#88459a", "#977111")
TITLES = {"block": "Block onto disc", "open_microwave": "Microwave opening"}


def summary(samples):
    result = []
    for arm in ORDER:
        rows = [r for r in samples if r["arm"] == arm]
        if [int(r["index"]) for r in rows] != list(range(50)):
            raise ValueError("Incomplete or unordered scene set")
        stats = {}
        for k in (
            "token",
            "unpad_token",
            "training_loss",
            "chunk",
            "tokens",
            "robust",
            "motion",
            "posture",
            "seconds",
            "retries",
        ):
            stats[k], stats[k + "_lo"], stats[k + "_hi"] = mean_interval(
                [[float(r[k]) for r in rows]]
            )
        result.append(dict(arm=arm, strict=sum(r["strict"] == "True" for r in rows), **stats))
    return result


def matched_pairs(candidates):
    """Check whether NLL spread persists among candidates with similar measured properties."""
    groups = defaultdict(list)
    for r in candidates:
        groups[int(r["index"])].append(r)
    for index, group in sorted(groups.items()):
        eligible = []
        for a, b in combinations(group, 2):
            if a["strict"] != b["strict"] or a["retries"] != b["retries"]:
                continue
            if abs(int(a["steps"]) - int(b["steps"])) > 7:
                continue
            if abs(float(a["robust"]) - float(b["robust"])) > 0.125:
                continue
            if abs(float(a["tokens"]) - float(b["tokens"])) > 0.5:
                continue
            low, high = sorted((a, b), key=lambda r: float(r["token"]))
            eligible.append(
                dict(
                    index=index,
                    low=low["candidate"],
                    high=high["candidate"],
                    gap=float(high["token"]) - float(low["token"]),
                )
            )
        if eligible:
            yield dict(**max(eligible, key=lambda r: r["gap"]), eligible=len(eligible))


def plot(task):
    folder = OUT / task
    samples = read(folder / "selected.csv")
    write(folder / "matched_pairs.csv", list(matched_pairs(read(folder / "candidates.csv"))))
    stats = summary(samples)
    write(folder / "means.csv", stats)
    ids = {k: [r["candidate"] for r in samples if r["arm"] == k] for k in ORDER}
    write(
        folder / "overlap.csv",
        [
            dict(a=a, b=b, same=sum(x == y for x, y in zip(ids[a], ids[b], strict=True)))
            for a, b in combinations(ORDER, 2)
        ],
    )
    fig, ax = plt.subplots(figsize=(9.2, 4.65))
    fig.subplots_adjust(top=0.79, bottom=0.16, left=0.2, right=0.96)
    fig.text(0.04, 0.905, TITLES[task] + "   /   Frozen action NLL", weight="bold", size=16)
    fig.text(
        0.04,
        0.835,
        "50 matched scenes   ·   dots show individual demos   ·   diamonds show means with 95% CIs",
        size=10,
        color="#345265",
    )
    for i, (k, c, r) in enumerate(zip(ORDER, COLORS, stats, strict=True)):
        values = np.array([float(t["token"]) for t in samples if t["arm"] == k])
        jitter = np.random.default_rng(111).uniform(-0.20, 0.20, len(values))
        ax.scatter(values, -i + jitter, color=c, s=14, alpha=0.4, linewidths=0)
        mu = r["token"]
        ax.errorbar(
            mu,
            -i,
            xerr=[[mu - r["token_lo"]], [r["token_hi"] - mu]],
            fmt="D",
            color=c,
            markeredgecolor="white",
            ms=8,
            capsize=5,
            elinewidth=2,
            capthick=2,
        )
    ax.axhline(-2.5, color="#ccd4d7", lw=1)
    ax.set_yticks(-np.arange(6), NAMES)
    ax.grid(axis="x", alpha=0.2)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.set_xlabel("Nats per FAST action token", labelpad=6)
    fig.savefig(folder / "separation.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=TASKS)
    plot(p.parse_args().task)
