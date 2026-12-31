"""Select exactly one successful demonstration per training scene for each arm."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from selection_data import COUNT, ROOT, SIGMA, TASKS, TRIALS, VARIANTS
from study import DROID_ROOT, HZ

OUT = Path("docs/results/franka_selection")


def style(task, root):
    """Apply the same DROID motion encoder and posture prior as the baseline study."""
    from style_rank import MAXLEN, WINDOWS, scorer, windows

    from datafarm_pyroki import load_encoder, load_joint_prior

    fn = scorer(load_encoder(), load_joint_prior())
    batch = 120
    scores = {}
    for index in range(50):
        folder = root / task / str(index)
        records = json.loads((folder / "manifest.json").read_text())
        candidates = {}
        for r in records:
            j = r["candidate"]
            with np.load(folder / f"{j:02}.npz") as f:
                q = f["qpos"][:, :7]
                dt = float(f["dt"])
                n = len(f["actions"])
                if (
                    json.loads(str(f["record"])) != r
                    or n != r["steps"]
                    or not np.array_equal(f["ticks"], np.rint(np.arange(n) / (HZ * dt)))
                ):
                    raise ValueError("Trace and manifest disagree")
            grid = np.arange(n) / (HZ * dt)
            candidates[j] = np.stack(
                [np.interp(grid, np.arange(len(q)), a) for a in q.T], axis=1
            ).astype("f")
        samples = list(windows(task, index, candidates))
        values = defaultdict(list)
        for start in range(0, len(samples), batch):
            group = samples[start : start + batch]
            x = np.stack([np.pad(q, ((0, MAXLEN - len(q)), (0, 0))) for _, _, _, q in group])
            y = np.asarray(fn(x, np.array([len(q) for _, _, _, q in group])))
            for (j, _, _, _), v in zip(group, y, strict=True):
                values[j].append(v)
        if len(values) != COUNT or any(len(v) != WINDOWS for v in values.values()):
            raise ValueError("Incomplete style measurements")
        for j, v in values.items():
            scores[index, j] = np.mean(v, axis=0, dtype=float)
    return scores


def pool(task, root):
    from action_nll_report import episode, read

    styles = style(task, root)
    for start in range(0, 50, 5):
        groups = defaultdict(list)
        for row in read(root / task / f"nll-{start:02}.csv"):
            groups[int(row["index"]), int(row["candidate"])].append(row)
        if len(groups) != 5 * COUNT:
            raise ValueError("Missing likelihood scores")
        for i in range(start, start + 5):
            folder = root / task / str(i)
            records = json.loads((folder / "manifest.json").read_text())
            screen = json.loads((folder / "robust.json").read_text())
            if screen["sigma"] != SIGMA:
                raise ValueError("Mismatched perturbation scale")
            outcomes = screen["outcomes"]
            for j, (r, wins) in enumerate(zip(records, outcomes, strict=True)):
                if (r["task"], r["seed"], r["index"], r["candidate"]) != (task, i, i, j):
                    raise ValueError("Scene mismatch")
                if len(wins) != TRIALS or not set(wins) <= {0, 1}:
                    raise ValueError("Invalid perturbation screen")
                group = groups[i, j]
                rig = "right" if i % 2 == 0 else "left"
                if not group or any(
                    int(g["seed"]) != i or g["rig"] != rig or int(g["steps"]) != r["steps"]
                    for g in group
                ):
                    raise ValueError("Unmatched score")
                motion, posture = styles[i, j]
                yield dict(
                    **r,
                    rig=rig,
                    seconds=r["steps"] / HZ,
                    robust=sum(wins) / TRIALS,
                    perturbations="".join(map(str, wins)),
                    motion=motion,
                    posture=posture,
                    **episode(group),
                )


def choose(rows):
    task = rows[0]["task"]
    index = int(rows[0]["index"])
    if len(rows) != COUNT or {int(r["candidate"]) for r in rows} != set(range(COUNT)):
        raise ValueError("Incomplete candidate set")
    if any(r["task"] != task or int(r["index"]) != index or int(r["seed"]) != index for r in rows):
        raise ValueError("Candidates must have a common scene")
    rows = sorted(rows, key=lambda r: int(r["candidate"]))
    rng = np.random.default_rng([931, TASKS.index(task), index])
    random = rows[rng.integers(COUNT)]
    # Shuffle first, so equally robust candidates break ties independently of likelihood.
    top = sorted([rows[i] for i in rng.permutation(COUNT)], key=lambda r: -float(r["robust"]))[
        : COUNT // 4
    ]
    ordered = sorted(rows, key=lambda r: float(r["token"]))
    middle = COUNT // 2 - rng.integers(2)
    return dict(
        random=random,
        low=ordered[0],
        median=ordered[middle],
        high=ordered[-1],
        motion=min(rows, key=lambda r: float(r["motion"])),
        robust=min(top, key=lambda r: float(r["token"])),
    )


def select(data):
    groups = defaultdict(list)
    for r in data:
        groups[int(r["index"])].append(r)
    if sorted(groups) != list(range(50)):
        raise ValueError("Expected 50 training scenes")
    return [dict(arm=k, **r) for i in range(50) for k, r in choose(groups[i]).items()]


def separation(selected):
    from paired import mean_interval

    diffs = []
    for metric in ("token", "unpad_token"):
        scores = {
            k: np.array([float(r[metric]) for r in selected if r["arm"] == k]) for k in VARIANTS
        }
        for a, b in [("low", "median"), ("median", "high"), ("low", "high")]:
            x, y = scores[a], scores[b]
            gap, lo, hi = mean_interval([y - x])
            diffs.append(
                dict(
                    metric=metric,
                    lower=a,
                    higher=b,
                    gap=gap,
                    lo=lo,
                    hi=hi,
                    ordered=int(np.sum(y > x)),
                    probability=float((y[:, None] > x).mean()),
                    standardized=gap / np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2),
                )
            )
    return diffs


def check(diffs):
    for row in diffs:
        extremes = row["lower"] == "low" and row["higher"] == "high"
        if (
            row["lo"] <= 0
            or row["gap"] < (0.25 if extremes else 0.1)
            or (extremes and (row["probability"] < 0.9 or row["ordered"] < 48))
        ):
            raise ValueError(f"Insufficient separation: {row}")


def install(task, selected):
    """Link the exact scored RGB, states and labels. Refuse to change existing inputs."""
    if len(selected) != 50 * len(VARIANTS):
        raise ValueError("Incomplete selection")
    for arm in VARIANTS:
        arm_rows = [r for r in selected if r["arm"] == arm]
        if [int(r["index"]) for r in arm_rows] != list(range(50)):
            raise ValueError("Unmatched datasets")
        for r in arm_rows:
            i = int(r["index"])
            source = ROOT / task / str(i) / f"rgb-{int(r['candidate']):02}.npz"
            target = DROID_ROOT / arm / task / f"{i:03}.npz"
            with np.load(source) as f:
                if (
                    r["task"] != task
                    or int(f["seed"]) != int(r["seed"])
                    or str(f["rig"]) != r["rig"]
                    or len(f["actions"]) != int(r["steps"])
                ):
                    raise ValueError("Training example mismatch")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.symlink_to(source.resolve())
            if not target.samefile(source):
                raise ValueError("Refusing to relabel a dataset")
    folder = Path("work/droid-replay") / task
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "variants.txt").write_text("".join(v + "\n" for v in VARIANTS))
    (folder / "seeds.json").write_text(json.dumps(list(range(50))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("score", "select", "install"))
    p.add_argument("task", choices=TASKS)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    folder = args.out / args.task
    if args.action == "install":
        with (folder / "selected.csv").open() as f:
            install(args.task, list(csv.DictReader(f)))
    else:
        from action_nll_report import read, write

        folder.mkdir(parents=True, exist_ok=True)
        if args.action == "score":
            write(folder / "candidates.csv", list(pool(args.task, args.root)))
        chosen = select(read(folder / "candidates.csv"))
        diffs = separation(chosen)
        write(folder / "separation.csv", diffs)
        for r in diffs:
            print(r)
        check(diffs)
        write(folder / "selected.csv", chosen)
