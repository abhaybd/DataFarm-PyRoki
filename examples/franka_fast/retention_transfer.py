"""Compare in-bowl events across renderers, prompts and microwave fine-tunes on fresh seeds."""

import argparse
import csv
from pathlib import Path

import numpy as np
from paired import wilson
from retention_report import summarize
from retention_rgb_report import load, report

RUNS = [f"droid-{method}-open_microwave-50" for method in ("ocbench", "datafarm", "tamp")]


def contrast(task, label, condition, baseline, *, prompts=False):
    if prompts:
        # The placebo records the in-bowl event under a different request.
        if any(
            condition[i]["prompt"] == row["prompt"]
            or condition[i]["task"] != task
            or row["task"] != "beside_" + task
            for i, row in baseline.items()
        ):
            raise ValueError("Expected an alternate destination instruction")
        baseline = {
            i: dict(row, task=task, prompt=condition[i]["prompt"]) for i, row in baseline.items()
        }
    stats = summarize(condition, baseline, event="pick_place")
    return dict(
        task=task,
        contrast=label,
        n=len(baseline),
        reference=stats["before"],
        placements=stats["wins"],
        difference=stats["change"],
        lo95=stats["change_lo95"],
        hi95=stats["change_hi95"],
    )


def paired_methods(out, *, stable=False):
    """Estimate before and after rates on all scenes, resampling pairs within task and rig."""
    rng = np.random.default_rng(42)
    rows = []
    groups = []
    for task in ("bowl", "tabletop"):
        with (out / task / "filament" / "trials.csv").open() as f:
            trials = list(csv.DictReader(f))
        if stable:
            with (out / task / "filament" / "grasp.csv").open() as f:
                results = {(r["seed"], r["run"]): r["stable_release"] for r in csv.DictReader(f)}
            for trial in trials:
                key = trial["seed"], trial["run"]
                if (trial["reached"] == "True") != (key in results):
                    raise ValueError("Incomplete terminal-state audit")
                trial["pick_place"] = results.get(key, "False")
        for rig in ("left", "right"):
            outcomes = {}
            for row in trials:
                if row["rig"] == rig:
                    outcomes.setdefault(row["seed"], {})[row["run"]] = int(
                        row["pick_place"] == "True"
                    )
            if len(outcomes) != 30:
                raise ValueError("Expected 30 paired scenes per rig")
            matrix = np.array([[r[k] for k in ["untuned", *RUNS]] for r in outcomes.values()])
            indices = rng.integers(30, size=(10000, 30))
            groups.append((matrix, matrix[indices]))
    for name, selection in [("bowl", groups[:2]), ("tabletop", groups[2:]), ("pooled", groups)]:
        true, draws = zip(*selection, strict=True)
        obs = np.concatenate(true)
        resampled = np.concatenate(draws, axis=1)
        n = len(obs)
        wins = obs.sum(axis=0)
        before, before_lo, before_hi = wilson(int(wins[0]), n)
        rates = resampled.mean(axis=1)
        for i, run in enumerate(RUNS, 1):
            after, after_lo, after_hi = wilson(int(wins[i]), n)
            lower, upper = np.quantile(rates[:, i] - rates[:, 0], [0.025, 0.975])
            rows.append(
                dict(
                    task=name,
                    method=run,
                    trials=n,
                    before_wins=wins[0],
                    before_rate=before,
                    before_lo95=before_lo,
                    before_hi95=before_hi,
                    after_wins=wins[i],
                    after_rate=after,
                    after_lo95=after_lo,
                    after_hi95=after_hi,
                    difference=after - before,
                    lo95=lower,
                    hi95=upper,
                )
            )
    with (out / ("stable_methods.csv" if stable else "methods.csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(root, out):
    contrasts = []
    for task, start in (("bowl", 13000), ("tabletop", 14000)):

        def trials(condition, control=False):
            name = "beside_" + task if control else task
            return load(root, condition, "untuned", name, start, 60)

        ref = trials("filament")
        contrasts.append(contrast(task, "filament_minus_classic", ref, trials("classic")))
        contrasts.append(
            contrast(task, "in_minus_beside", ref, trials("filament", True), prompts=True)
        )
        report(root, [task], ["classic"], [], start, 60, out / task / "classic")
        report(root, [task], ["filament"], RUNS, start, 60, out / task / "filament")
        report(root, ["beside_" + task], ["filament"], [], start, 60, out / task / "control")
        if task == "tabletop":
            imp = trials("filament-hybrid")
            contrasts.append(contrast(task, "hybrid_minus_servo", imp, ref))
            contrasts.append(
                contrast(
                    task,
                    "hybrid_in_minus_beside",
                    imp,
                    trials("filament-hybrid", True),
                    prompts=True,
                )
            )
            report(
                root,
                [task, "beside_" + task],
                ["filament-hybrid"],
                [],
                start,
                60,
                out / task / "hybrid",
            )
    paired_methods(out)
    with (out / "contrasts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(contrasts[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(contrasts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("rgb"))
    p.add_argument("--out", type=Path, required=True)
    main(**vars(p.parse_args()))
