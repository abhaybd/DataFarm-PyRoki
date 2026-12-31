"""Compare executed demonstration windows using both frozen DATAFARM models."""

import argparse
import csv
import gzip
import io
import json
from collections import defaultdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from paired import mean_interval

from datafarm_pyroki import load_encoder, load_joint_prior

TASKS = ("block", "bowl", "open_drawer", "open_microwave", "mug")
WINDOWS = 12
MAXLEN = 95
HZ = 15
OUT = Path("docs/results/franka_style")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def groups(work):
    """Use shared successful scenes within each experiment. Never pool different resets."""
    original = work / "original/selected"
    for task in ("open_microwave", "block"):
        folder = original / task
        seeds = set(json.loads((folder / "seeds.json").read_text()))
        methods = (folder / "variants.txt").read_text().splitlines()
        if task == "open_microwave":
            for method in ("ocbench", "tamp"):
                run = f"droid-{method}-{task}-50-lora64"
                manifest = work / "retention/constant/runs" / run / "manifest.json"
                seeds.intersection_update(json.loads(manifest.read_text())["seeds"][task])
        for seed in sorted(seeds):
            paths = {m: folder / str(seed) / m for m in methods}
            if task == "open_microwave":
                for m in ("ocbench", "tamp"):
                    paths[m] = work / "retention/remote-replay" / task / str(seed) / m
            yield "droid", task, seed, paths

    archive = read(work / "franka-assets/fast-demos.csv")
    port = read(Path("docs/results/franka_faithful/demos.csv"))
    limited = read(Path("docs/results/franka_tamp_limits.csv"))
    for task in TASKS:
        roots = dict(
            datafarm=work / "franka-tiptop",
            ocbench=work / "franka-assets",
            tamp=work / "franka-assets",
        )
        sets = [
            {
                int(r["seed"])
                for r in (port if m == "datafarm" else archive)
                if r["method"] == m and r["task"] == task
            }
            for m in roots
        ]
        additional = {
            int(r["seed"]) for r in limited if r["task"] == task and r["success"] == "True"
        }
        for seed in sorted(set.intersection(*sets)):
            paths = {m: base / task / str(seed) / m for m, base in roots.items()}
            if seed in additional:
                paths["tamp_limits"] = work / "tamp-clock/benchmark" / task / str(seed) / "tamp"
            yield "archive", task, seed, paths

    folder = work / "ablate/paired/selected"
    variants = (folder / "variants.txt").read_text().splitlines()
    for seed in json.loads((folder / "seeds.json").read_text()):
        yield (
            "ablation",
            "open_microwave",
            seed,
            {m: folder / "open_microwave" / str(seed) / m for m in variants},
        )


def measured(folder, replay):
    with np.load(folder / "trajectory.npz") as f:
        q = f["qpos"][:, :7]
        dt = float(f["dt"])
    if q.shape[1] != 7 or not np.isfinite(q).all() or not np.isclose(dt, 0.02):
        raise ValueError(f"Unexpected 50 Hz trace in {folder}")
    if replay:
        # Stop at the last action label, before replay's extra settling period.
        with np.load(folder / "targets.npz") as f:
            n = len(f["ticks"])
            if not np.array_equal(f["ticks"], np.rint(np.arange(n) / (HZ * dt))):
                raise ValueError(f"Unexpected observation ticks in {folder}")
    else:
        n = int((len(q) - 1) * dt * HZ) + 1
    grid = np.arange(n) / (HZ * dt)
    if grid[-1] > len(q) - 1 + 1e-6:
        raise ValueError(f"Truncated trace in {folder}")
    # Interpolate at true 15 Hz to avoid injecting 3/4-tick jitter into jerk.
    return np.stack([np.interp(grid, np.arange(len(q)), j) for j in q.T], axis=1).astype("f")


def windows(task, seed, series):
    # Shared relative starts and lengths, without changing motion speed.
    rng = np.random.default_rng([42, TASKS.index(task), seed])
    shortest = min(map(len, series.values()))
    if shortest < 50:
        raise ValueError("Too short for reference-length sampling")
    for index in range(WINDOWS):
        length = min(int(rng.integers(50, MAXLEN + 1)), shortest)
        fraction = rng.random()
        for method, q in series.items():
            start = int(fraction * (len(q) - length + 1))
            yield method, index, start, q[start : start + length]


def scorer(encoder, prior):
    @jax.jit
    def score(q, lengths):
        # Each derivative uses one-sided differences at the true window endpoints.
        t = jnp.arange(q.shape[1])[None, :]
        mask = t < lengths[:, None]

        def diff(x):
            a = jnp.maximum(t - 1, 0)
            b = jnp.minimum(t + 1, lengths[:, None] - 1)
            d = jnp.take_along_axis(x, b[..., None], axis=1) - jnp.take_along_axis(
                x, a[..., None], axis=1
            )
            return d / (jnp.maximum(b - a, 1)[..., None] / HZ)

        v = diff(q)
        a = diff(v)
        x = (jnp.concatenate([q, v, a, diff(a)], axis=-1) - encoder.chan_mu) / encoder.chan_sd
        latent, _ = encoder.encode(
            jnp.where(mask[..., None], x, 0).transpose(0, 2, 1),
            mask[:, None, :].astype(x.dtype),
            padding_exact=True,
        )
        distance = jnp.sum(
            ((latent - encoder.latent_mean) @ encoder.precision_cholesky) ** 2, axis=-1
        )
        nll = jnp.where(mask, prior.nll(q), 0).sum(1) / lengths
        return jnp.stack([distance, nll], axis=1)

    return score


def collect(work, score, batch=128):
    rows = []
    inputs = np.zeros((batch, MAXLEN, 7), dtype=np.float32)
    lengths = np.full(batch, MAXLEN, dtype=np.int32)

    def flush(n):
        values = np.asarray(score(inputs, lengths))[:n]
        if not np.isfinite(values).all():
            raise ValueError("Invalid model output")
        for r, (motion, posture) in zip(rows[-n:], values, strict=True):
            r.update(motion=float(motion), posture=float(posture))

    for cohort, task, seed, paths in groups(work):
        series = {m: measured(p, cohort != "archive") for m, p in paths.items()}
        for m, i, start, q in windows(task, seed, series):
            b = len(rows) % batch
            inputs[b, : len(q)] = q
            lengths[b] = len(q)
            rows.append(
                dict(
                    cohort=cohort,
                    task=task,
                    seed=seed,
                    method=m,
                    window=i,
                    start_frame=start,
                    frames=len(q),
                )
            )
            if b == batch - 1:
                flush(batch)
    if len(rows) % batch:
        flush(len(rows) % batch)
    return rows


def rank_segments(rows):
    buckets = defaultdict(list)
    for r in rows:
        buckets[r["cohort"], r["task"]].append(r)
    for group in buckets.values():
        for metric in ("motion", "posture"):
            for index, row in enumerate(sorted(group, key=lambda r: r[metric]), 1):
                row[f"{metric}_rank"] = index


def aggregate(rows):
    scenes = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ("cohort", "task", "method", "seed"))
        scenes[key].append((row["motion"], row["posture"]))
    values = defaultdict(dict)
    for (c, t, m, s), samples in scenes.items():
        if len(samples) != WINDOWS:
            raise ValueError("Missing segments")
        values[c, t, m][s] = np.asarray(samples)
    for t in TASKS:
        ids = values.pop(("archive", t, "tamp_limits"))
        if not ids:
            raise ValueError(f"No matched limited-clock trials for {t}")
        values["clocks", t, "tamp_limits"] = ids
        for m in ("ocbench", "datafarm", "tamp"):
            values["clocks", t, m] = {s: values["archive", t, m][s] for s in ids}
    return values


def summarize(values):
    rows = []
    for cohort in sorted({c for c, t, m in values}):
        tasks = sorted({t for c, t, m in values if c == cohort})
        for task in tasks + (["pooled"] if cohort in ("archive", "clocks") else []):
            subset = tasks if task == "pooled" else [task]
            methods = sorted({m for c, t, m in values if c == cohort and t in subset})
            ref = "intact" if cohort == "ablation" else "datafarm"
            for metric, idx in [("motion", 0), ("posture", 1)]:
                scores = []
                for m in methods:
                    groups, paired = [], []
                    for t in subset:
                        a = values[cohort, t, m]
                        b = values[cohort, t, ref]
                        if a.keys() != b.keys():
                            raise ValueError("Unpaired scenes")
                        groups.append([a[s][:, idx].mean() for s in sorted(a)])
                        paired.append([(a[s][:, idx] - b[s][:, idx]).mean() for s in sorted(a)])
                    mean, lo, hi = mean_interval(groups)
                    diff, dlo, dhi = mean_interval(paired)
                    scores.append(
                        dict(
                            cohort=cohort,
                            task=task,
                            metric=metric,
                            method=m,
                            scenes=sum(map(len, groups)),
                            mean=mean,
                            median_window=np.median([x[:, idx] for x in a.values()])
                            if task != "pooled"
                            else None,
                            lo95=lo,
                            hi95=hi,
                            reference=ref,
                            delta=diff,
                            delta_lo95=dlo,
                            delta_hi95=dhi,
                        )
                    )
                for rank, r in enumerate(sorted(scores, key=lambda r: r["mean"]), 1):
                    rows.append(dict(rank=rank, **r))
    return rows


def write(stream, rows):
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    rows = collect(args.work, scorer(load_encoder(), load_joint_prior()))
    rank_segments(rows)
    print(len(rows), "windows", flush=True)
    ranks = summarize(aggregate(rows))
    args.out.mkdir(exist_ok=True, parents=True)
    with gzip.GzipFile(args.out / "segments.csv.gz", "wb", mtime=0) as f:
        with io.TextIOWrapper(f, newline="") as stream:
            write(stream, rows)
    with (args.out / "rankings.csv").open("w", newline="") as stream:
        write(stream, ranks)
