"""Replay a short prefix of each LoRA-64 run without saving or replacing any weights."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from action_nll import SETS

STEPS = (10, 50, 100)
RUNS = [(i, 42) for i in range(len(SETS))] + [
    (i, 43) for i, (c, _, _) in enumerate(SETS) if c == "original"
]


def probe_indices(sizes, batch_size):
    """Choose the same probe starts across seeds, disjoint from both training prefixes."""
    unseen = [set(range(n)) for n in sizes]
    for seed in (42, 43):
        rng = np.random.default_rng(seed)
        for _ in range(STEPS[-1] * batch_size):
            ep = rng.integers(len(sizes))
            unseen[ep].discard(rng.integers(sizes[ep]))
    for available in unseen:
        if len(available) < batch_size:
            raise ValueError("Too few unused synthetic observation starts")
        yield np.array(sorted(available))[np.linspace(0, len(available) - 1, batch_size, dtype=int)]


def probes(data, codec, matched):
    import cv2
    from dataset import BATCH, batch, human_batches
    from study import OBS_STRIDE, chunk

    toys = [(str(ep), obs) for ep, _, obs in human_batches(codec, droid=True)]
    human = []
    for path in sorted(matched.glob("*.npz")):
        with np.load(path) as f:
            rgb, states, actions = f["images"], f["states"], f["actions"]
            prompt = str(f["prompt"])
        samples = [
            codec.example(prompt, rgb[:, j], states[j], actions[j])
            for j in np.linspace(0, 15, BATCH, dtype=int)
        ]
        human.append((path.stem, batch(samples, droid=True)))
    if len(toys) != 62 or len(human) != 97:
        raise ValueError("Incomplete human probes")
    sizes = [len(ep[3]) - 1 for ep in data.episodes]
    synthetic = []
    for i, indices in enumerate(probe_indices(sizes, BATCH)):
        prompt, states, actions, ends, frames = data.episodes[i]
        samples = []
        for j in indices:
            rgb = cv2.imdecode(frames[ends[j] : ends[j + 1]], cv2.IMREAD_COLOR)[:, :, ::-1]
            t = j * OBS_STRIDE
            samples.append(
                codec.example(prompt, (rgb[:, :224], rgb[:, 224:]), states[t], chunk(actions, t))
            )
        synthetic.append((str(i), batch(samples, droid=True)))
    return dict(toys=toys, droid=human, synthetic=synthetic)


def replay(index, previous, matched, out):
    import jax
    import jax.numpy as jnp
    import optax
    from dataset import BASE, BATCH, INITIALIZATION, Codec, Demonstrations
    from regularization import init_adapters
    from retention import LENGTH
    from retention_long import CONSTANT_LR, INITIAL_LR, WARMUP_STEPS, extended_schedule
    from study import Run
    from train import initialize, training_ops

    if INITIALIZATION != "pi0_fast_droid" or jax.default_backend() != "gpu":
        raise ValueError("Expected pi0_fast_droid on GPU")
    idx, seed = RUNS[index]
    cohort, task, method = SETS[idx]
    root = previous if cohort == "constant" else Path(".")
    run = Run(50, task, method)
    suffix = "" if seed == 42 else f"-s{seed}"
    folder = root / "runs" / f"droid-{run.name}{suffix}-lora64"
    meta = json.loads((folder / "manifest.json").read_text())
    reference = {
        r["step"]: r["loss"]
        for r in map(json.loads, (folder / "loss.jsonl").read_text().splitlines())
    }
    start = time.monotonic()
    print(index, folder, jax.devices())
    codec = Codec(stats_path=BASE / "assets/droid/norm_stats.json", length=LENGTH)
    data = Demonstrations(run, codec, droid=True, seed=seed, root=root)
    expected = dict(
        seed=seed,
        seeds=data.seeds,
        initialization=INITIALIZATION,
        batch=BATCH,
        lora_rank=64,
        lora_alpha=64,
        initial_lr=INITIAL_LR,
        constant_lr=CONSTANT_LR,
        warmup_steps=WARMUP_STEPS,
        schedule="warmup_constant",
    )
    if any(meta[k] != v for k, v in expected.items()):
        raise ValueError("Training setup mismatch")
    groups = probes(data, codec, matched)
    print("Loaded probes", time.monotonic() - start)
    graph, frozen = initialize(LENGTH)
    key = jax.random.key(seed)
    p = init_adapters(frozen.to_pure_dict(), 64, key)
    initial = jax.tree.map(jnp.copy, p)
    optim, loss, update = training_ops(graph, 64, extended_schedule())
    opt = jax.jit(optim.init)(p)

    def batch_loss(w, obs, base):
        return loss(w, obs, jax.random.key(0), False, base).mean()

    predict = jax.jit(batch_loss)

    @jax.jit
    def accumulate(w, obs, base, total):
        value, grad = jax.value_and_grad(batch_loss)(w, obs, base)
        return value, jax.tree.map(jnp.add, total, grad)

    @jax.jit
    def dot(x, y):
        return sum(jax.tree.leaves(jax.tree.map(jnp.vdot, x, y)))

    norm = jax.jit(optax.global_norm)
    gradients = {}
    result = dict(
        index=index,
        cohort=cohort,
        task=task,
        method=method,
        seed=seed,
        probes={},
        updates={},
        checks={},
    )
    out.mkdir(exist_ok=True, parents=True)
    dest = out / f"run-{index:02}.json"

    def save():
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, allow_nan=False))
        tmp.replace(dest)

    def evaluate(step):
        result["probes"][step] = {}
        for name, batches in groups.items():
            values = {}
            if step == 0:
                total = jax.tree.map(jnp.zeros_like, p)
            for episode, obs in batches:
                if step == 0:
                    value, total = accumulate(p, obs, frozen, total)
                else:
                    value = predict(p, obs, frozen)
                values.setdefault(episode, []).append(float(value))
            if step == 0:
                gradients[name] = jax.tree.map(lambda v: v / len(batches), total)
            values = {k: float(np.mean(v)) for k, v in values.items()}
            result["probes"][step][name] = values
            print(step, name, np.mean(list(values.values())), round(time.monotonic() - start, 1))
        if step == 0:
            norms = {name: float(norm(g)) for name, g in gradients.items()}
            result["norms"] = norms
            result["cosine"] = {
                k: float(dot(g, gradients["synthetic"])) / (norms[k] * norms["synthetic"])
                for k, g in gradients.items()
                if k != "synthetic"
            }
            print(norms, result["cosine"])
        save()

    evaluate(0)
    subtract = jax.jit(lambda a, b: jax.tree.map(jnp.subtract, a, b))
    for step in range(1, STEPS[-1] + 1):
        p, opt, value = update(p, opt, data.next_batch(), jax.random.fold_in(key, step), frozen)
        if step in reference:
            result["checks"][step] = [float(value), reference[step]]
            print("loss", step, result["checks"][step], round(time.monotonic() - start, 1))
        if step == 1 or step in STEPS:
            delta = subtract(p, initial)
            result["updates"][step] = dict(
                norm=float(norm(delta)), **{k: float(dot(g, delta)) for k, g in gradients.items()}
            )
        if step in STEPS:
            evaluate(step)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, choices=range(len(RUNS)))
    parser.add_argument("--previous", type=Path, default=Path("../franka-fast-retention-constant"))
    parser.add_argument(
        "--matched", type=Path, default=Path("../franka-fast-droid/work/human/matched")
    )
    parser.add_argument("--out", type=Path, default=Path("virtual-update"))
    replay(**vars(parser.parse_args()))
