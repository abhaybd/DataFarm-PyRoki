"""Intermediate OpenPI snapshots for the extended microwave pilot."""

import json
import subprocess

import numpy as np

EARLY_STEPS = (250, 500, 750, 1000)
STEPS = (1500, 3000, 6000, 9000, 12000)
REFERENCE_STEP = 3000
WARMUP_STEPS = 150
INITIAL_LR = 1e-7
CONSTANT_LR = 1e-5


def extended_schedule():
    """Linear warmup, then Optax holds the final value for all remaining updates."""
    import optax

    return optax.linear_schedule(INITIAL_LR, CONSTANT_LR, WARMUP_STEPS)


def checkpoint_name(run, step):
    return f"{run}-step{step}"


def snapshot(directory, manifest, params, step, *, submit):
    """Copy to host for export, preserving the live FP32 parameters and Adam moments."""
    import jax
    import jax.numpy as jnp
    import orbax.checkpoint as ocp

    name = checkpoint_name(directory.name, step)
    folder = directory.parent / name
    folder.mkdir()
    weights = jax.tree.map(lambda v: np.asarray(v).astype(jnp.bfloat16), params.to_pure_dict())
    with ocp.PyTreeCheckpointer() as checkpointer:
        checkpointer.save((folder / "params").resolve(), {"params": weights})
    (folder / "manifest.json").write_text(
        json.dumps(dict(manifest, run=name, steps=step, parent=directory.name), indent=2)
    )
    (folder / "complete").touch()
    print("Saved", name, flush=True)
    if submit:
        job = subprocess.run(
            ["sbatch", "--parsable", "examples/franka_fast/retention_long_eval.sh", name],
            text=True,
            capture_output=True,
        )
        if job.returncode:
            # Keep training even if Slurm is temporarily unavailable.
            print("Evaluation submission failed", name, job.stderr, flush=True)
        else:
            (folder / "eval_job").write_text(job.stdout)
            print("Evaluation", name, job.stdout.strip(), flush=True)
