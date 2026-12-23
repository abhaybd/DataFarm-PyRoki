"""Score held-out human trajectories and fresh closed-loop simulator episodes."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco as mj
import numpy as np
from _franka_rollout import DT, MAX_SPEED, Episode, RejectedRollout
from _franka_tasks import Task
from _pick_place_scene import fetch_assets
from dataset import BASE, BATCH, INITIALIZATION, LENGTH, Codec, batch
from flax import nnx
from openpi.models import model, pi0_fast
from prepare import views
from study import EVAL_START, GRID, HORIZON, HZ, PROMPTS, TIMING_GRID, sample_chunks, state

EXECUTE = 9
PERIOD = round(EXECUTE / HZ / DT)
DECISIONS = 50


def track(episode, actions):
    """Track 0.6 s of predicted velocities on the existing 50 Hz controls."""
    targets = episode.data.qpos[:7].copy()
    v = np.clip(actions[:EXECUTE, :7], -MAX_SPEED, MAX_SPEED)
    grip = np.clip(actions[:EXECUTE, 7], 0, 1)
    lo, hi = episode.model.jnt_range[:7].T
    times = np.arange(EXECUTE + 1) / HZ
    positions = np.vstack([targets, targets + v.cumsum(0) / HZ])
    for k in range(1, PERIOD + 1):
        t = k * DT
        q = np.array([np.interp(t, times, column) for column in positions.T])
        episode.step(np.r_[np.clip(q, lo, hi), 255 * grip[int((k - 1) * DT * HZ)]])


def human(net, codec, directory, tasks):
    @jax.jit
    def score(p, obs):
        return nnx.merge(graph, p).compute_loss(
            jax.random.key(0), obs, jnp.zeros((BATCH, HORIZON, 8)), train=False
        )

    graph, params = nnx.split(net)
    rows = []
    for task in tasks:
        for path in sorted(Path("work/human/matched").glob(f"{task}-*.npz")):
            with np.load(path) as f:
                images, states, actions = f["images"], f["states"], f["actions"]
                name = str(f["prompt"])
                scores = []
                for start in range(0, len(states), BATCH):
                    obs = batch(
                        codec.example(name, images[:, i], states[i], actions[i])
                        for i in range(start, start + BATCH)
                    )
                    scores.extend(np.asarray(score(params, obs)).tolist())
                rows.append(
                    dict(
                        task=task,
                        prompt=name,
                        shard=int(f["shard"]),
                        episode=int(f["episode"]),
                        nll=scores,
                    )
                )
    (directory / "task-human.json").write_text(json.dumps(rows, allow_nan=False))
    print("Task-related human episodes", len(rows), flush=True)


def simulate(net, codec, directory, tasks, smoke):
    graph, params = nnx.split(net)

    @jax.jit
    def predict(p, obs, key, temperature):
        return nnx.merge(graph, p).sample_actions(
            key, obs, max_decoding_steps=100, temperature=temperature
        )

    assets = fetch_assets(Path("work/assets"))
    for task in tasks:
        results = []
        with ExitStack() as stack:
            episodes = []
            for i in range(20):
                t = Task.sample(task, EVAL_START + i)
                m = t.model(assets)
                m.vis.quality.offsamples = 0
                renderer = stack.enter_context(mj.Renderer(m, height=224, width=224))
                episodes.append((Episode(t, m), renderer))
            errors = [None] * len(episodes)
            retries = [[] for _ in episodes]
            for step in range(2 if smoke else DECISIONS):
                samples = []
                for ep, r in episodes:
                    rgb = views(r, ep.data)
                    samples.append(
                        codec.example(
                            PROMPTS[task], (rgb[:, :224], rgb[:, 224:]), state(ep.data.qpos)
                        )
                    )

                def draw(indices, attempt, temperature):
                    # One compiled shape for the initial pass and each retry.
                    # Padding only ever duplicates pending observations.
                    obs = batch(samples[indices[i % len(indices)]] for i in range(len(samples)))
                    key = jax.random.fold_in(jax.random.key(step), attempt)
                    return np.asarray(predict(params, obs, key, temperature))[: len(indices)]

                active = [i for i, reason in enumerate(errors) if reason is None]
                chunks = sample_chunks(active, draw, codec.decode)
                for i, (actions, attempts) in chunks.items():
                    if attempts:
                        retries[i].append(
                            dict(step=step, resamples=attempts, recovered=actions is not None)
                        )
                    if actions is None:
                        errors[i] = "FAST retries exhausted"
                        continue
                    try:
                        track(episodes[i][0], actions)
                    except RejectedRollout as exc:
                        errors[i] = str(exc)
                if step % 10 == 0:
                    print(task, step, "active", errors.count(None), flush=True)
                if all(errors):
                    break
            for i, (ep, _) in enumerate(episodes):
                result = ep.finish(directory / f"{task}-{EVAL_START + i}.npz", errors[i])
                results.append(
                    dict(seed=EVAL_START + i, task=task, decode_retries=retries[i], **result)
                )
        (directory / f"{task}.json").write_text(json.dumps(results, allow_nan=False))
        print(task, "success", sum(r["success"] for r in results), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--base", action="store_true")
    parser.add_argument(
        "--timing-pairs", action="store_true", help="Index the paired DATAFARM timing sweep"
    )
    args = parser.parse_args()
    run = (TIMING_GRID if args.timing_pairs else GRID)[args.index]
    source = BASE if args.smoke or args.base else Path("runs") / run.name
    directory = Path("rollouts") / ("smoke" if args.smoke else "base" if args.base else run.name)
    if source != BASE and not (source / "complete").exists():
        raise ValueError("Training incomplete")
    if source != BASE:
        manifest = json.loads((source / "manifest.json").read_text())
        if manifest.get("initialization", "pi0_fast_base") != INITIALIZATION:
            raise ValueError("Evaluation root and checkpoint initialization do not match")
    directory.mkdir(parents=True, exist_ok=True)
    config = pi0_fast.Pi0FASTConfig(action_dim=8, action_horizon=HORIZON, max_token_len=LENGTH)
    net = config.load(
        model.restore_params(source / "params", dtype=jnp.float32), remove_extra_params=False
    )
    codec = Codec()
    tasks = tuple(PROMPTS) if args.base else run.tasks
    human(net, codec, directory, tasks)
    simulate(net, codec, directory, tasks, args.smoke)
    (directory / "complete").touch()
