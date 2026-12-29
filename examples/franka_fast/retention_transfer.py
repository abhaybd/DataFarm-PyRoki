"""Compare in-bowl events across renderers, prompts and microwave fine-tunes on fresh seeds."""

import argparse
import csv
from pathlib import Path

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
        both=stats["retained"],
        difference=stats["change"],
        lo95=stats["change_lo95"],
        hi95=stats["change_hi95"],
    )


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
    with (out / "contrasts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(contrasts[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(contrasts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("rgb"))
    p.add_argument("--out", type=Path, required=True)
    main(**vars(p.parse_args()))
