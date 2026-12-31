"""Full and low-rank π0-FAST fine-tuning and paired human action likelihood evaluation."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
from dataset import BASE, BATCH, INITIALIZATION, LENGTH, Codec, Demonstrations, human_batches
from flax import nnx
from openpi.models import model, pi0_fast
from regularization import LORA_STEPS, RANKS, adapter_snapshot, init_adapters, merge_adapters
from retention_long import (
    CONSTANT_LR,
    EARLY_STEPS,
    INITIAL_LR,
    STEPS,
    WARMUP_STEPS,
    extended_schedule,
    snapshot,
)
from study import GRID, HORIZON


def initialize(length=LENGTH):
    config = pi0_fast.Pi0FASTConfig(action_dim=8, action_horizon=HORIZON, max_token_len=length)
    weights = model.restore_params(BASE / "params", dtype=jnp.float32)
    net = config.load(weights, remove_extra_params=False)
    graph, params = nnx.split(net)
    count = sum(x.size for x in jax.tree.leaves(params))
    print("Model parameters", count, flush=True)
    if count < 2_500_000_000:
        raise ValueError("Incomplete π0-FAST model")
    return graph, params


def training_ops(graph, rank, lr):
    """Shared FAST objective and optimizer for training and disposable updates."""
    optim = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(lr, b2=0.95, weight_decay=1e-10, mu_dtype=jnp.bfloat16),
    )

    def loss(p, obs, key, training, base=None):
        if base is not None:
            weights = merge_adapters(base.to_pure_dict(), p, rank)
            p = jax.tree.map(lambda x: x, base)
            p.replace_by_pure_dict(weights)
        net = nnx.merge(graph, p)
        action_shape = (obs.state.shape[0], HORIZON, 8)
        # OpenPI FAST takes the labels from tokenized_prompt and token_loss_mask.
        return net.compute_loss(key, obs, jnp.zeros(action_shape), train=training)

    @partial(jax.jit, donate_argnums=(0, 1))
    def update(p, opt, obs, key, base):
        value, grads = jax.value_and_grad(lambda w: loss(w, obs, key, True, base).mean())(p)
        delta, opt = optim.update(grads, opt, p)
        return optax.apply_updates(p, delta), opt, value

    return optim, loss, update


def train(
    run, smoke, *, droid=False, extended=False, early=False, submit_evals=False, rank=None, seed=42
):
    if jax.default_backend() != "gpu" or len(jax.devices()) != 1:
        raise RuntimeError(f"Expected one GPU, got {jax.devices()}")
    print(run, jax.devices(), flush=True)
    if droid and (INITIALIZATION != "pi0_fast_droid" or run.task == "all"):
        raise ValueError("Retention requires a single task and pi0_fast_droid")
    directory = Path("smoke" if smoke else "runs") / (("droid-" if droid else "") + run.name)
    if seed != 42:
        directory = directory.with_name(f"{directory.name}-s{seed}")
    snapshots = EARLY_STEPS if early else STEPS if extended else ()
    if rank is not None:
        if snapshots or submit_evals:
            raise ValueError("LoRA uses a separate snapshot and evaluation grid")
        snapshots = LORA_STEPS
    if snapshots:
        valid_task = run.task == "open_microwave" or (rank == 64 and run.task == "block")
        if not droid or smoke or not valid_task or run.budget != 50:
            raise ValueError("Extended training requires a supported 50-demo DROID task")
        suffix = f"lora{rank}" if rank else ("early" if early else "long")
        directory = directory.with_name(f"{directory.name}-{suffix}")
    if submit_evals and not snapshots:
        raise ValueError("Intermediate Slurm jobs require extended training")
    directory.mkdir(exist_ok=False, parents=True)
    if droid:
        from retention import LENGTH as droid_length

        codec = Codec(stats_path=BASE / "assets/droid/norm_stats.json", length=droid_length)
    else:
        codec = Codec()
    data = Demonstrations(run, codec, droid=droid, seed=seed)
    steps = 3 if smoke else 3000 * len(run.tasks)
    if snapshots:
        steps = snapshots[-1]
    manifest = dict(
        run=run.name,
        initialization=INITIALIZATION,
        seeds=data.seeds,
        steps=steps,
        batch=BATCH,
        seed=seed,
    )
    if droid:
        manifest.update(protocol="droid", run=directory.name)
    if snapshots:
        manifest.update(
            schedule="warmup_constant",
            warmup_steps=WARMUP_STEPS,
            initial_lr=INITIAL_LR,
            constant_lr=CONSTANT_LR,
            snapshots=snapshots,
        )
    graph, params = initialize(droid_length if droid else LENGTH)
    frozen = None
    if rank is not None:
        frozen = params
        params = init_adapters(frozen.to_pure_dict(), rank, jax.random.key(seed))
        count = sum(x.size for x in jax.tree.leaves(params))
        manifest.update(lora_rank=rank, lora_alpha=rank, trainable=count)
        print("Trainable LoRA parameters", count, flush=True)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if snapshots:
        lr = extended_schedule()
    else:
        lr = optax.warmup_cosine_decay_schedule(1e-7, 1e-5, min(150, steps // 3), steps, 1e-6)
    optim, loss, update = training_ops(graph, rank, lr)

    @jax.jit
    def predict(p, obs):
        return loss(p, obs, jax.random.key(0), False)

    def evaluate(p, label):
        rows = []
        for episode, prompt, obs in human_batches(codec, quick=smoke):
            values = np.asarray(predict(p, obs))
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite human loss")
            rows.append(dict(episode=episode, prompt=prompt, nll=values.tolist()))
        (directory / f"{label}.json").write_text(json.dumps(rows))
        print(label, "human NLL", np.mean([r["nll"] for r in rows]), flush=True)

    if not droid:
        evaluate(params, "before")
    opt = jax.jit(optim.init)(params)
    rng = jax.random.key(seed)
    start = time.monotonic()
    with ThreadPoolExecutor(1) as pool, (directory / "loss.jsonl").open("w") as metrics:
        batch = pool.submit(data.next_batch)
        for i in range(1, steps + 1):
            obs = batch.result()
            batch = pool.submit(data.next_batch)
            params, opt, value = update(params, opt, obs, jax.random.fold_in(rng, i), frozen)
            if i <= 3 or i % 50 == 0:
                value = float(value)
                if not np.isfinite(value):
                    raise ValueError(f"Nonfinite loss on step {i}")
                record = dict(step=i, loss=value, elapsed=time.monotonic() - start)
                if snapshots:
                    # The optimizer counts updates from zero.
                    record["lr"] = float(lr(i - 1))
                line = json.dumps(record)
                print(line, flush=True)
                print(line, file=metrics, flush=True)
            if i in snapshots:
                if rank is not None:
                    adapter_snapshot(directory, manifest, params, i)
                else:
                    snapshot(directory, manifest, params, i, submit=submit_evals)
    del opt
    if not smoke and not snapshots:
        # Store a standard standalone OpenPI parameter tree. Score the same
        # bfloat16 snapshot that will be used by the rollout evaluator.
        params = jax.tree.map(lambda v: v.astype(jnp.bfloat16), params)
        with ocp.PyTreeCheckpointer() as checkpointer:
            checkpointer.save((directory / "params").resolve(), {"params": params.to_pure_dict()})
        params = jax.tree.map(lambda v: v.astype(jnp.float32), params)
    if not droid:
        evaluate(params, "after")
    (directory / "complete").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--retention", action="store_true")
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--extended", action="store_true")
    schedule.add_argument(
        "--early", action="store_true", help="Replay the first 1,000 constant-schedule steps"
    )
    schedule.add_argument("--lora", type=int, choices=RANKS)
    parser.add_argument("--submit-evals", action="store_true")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--ablation", action="store_true")
    selection.add_argument("--matched-task", choices=("block", "open_microwave"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.ablation or args.matched_task:
        from study import Run

        if not args.retention or args.lora != 64:
            parser.error("Matched comparisons require --retention --lora 64")
        folder = Path("work/droid-replay") / (args.matched_task or "")
        variants = (folder / "variants.txt").read_text().splitlines()
        run = Run(50, args.matched_task or "open_microwave", variants[args.index])
    else:
        run = GRID[args.index]
    train(
        run,
        args.smoke,
        droid=args.retention,
        extended=args.extended,
        early=args.early,
        submit_evals=args.submit_evals,
        rank=args.lora,
        seed=args.seed,
    )
