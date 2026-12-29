"""Screen untuned π₀-FAST-DROID or measure a held-out task after single-task tuning."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from _franka_rollout import Episode, RejectedRollout
from _franka_tasks import Task
from _pick_place_scene import fetch_assets
from droid_sim import CHUNK, HEIGHT, RESET, RIGS, WIDTH, pad, track
from study import HORIZON, HZ, PROMPTS, sample_chunks, state

PROBES = {
    **PROMPTS,
    "lift": "pick up the red block",
    "push": "push the red block towards the green circle",
    "touch": "touch the red block with the gripper",
    "reach": "move the gripper just above the red block",
    "lift_mug": "pick up the mug",
    "topple": "knock over the mug",
}
LENGTH = 250


class Probe(Episode):
    def __init__(self, name, seed, assets):
        scene = "mug" if name in ("lift_mug", "topple") else "block"
        task = Task.sample(name if name in PROMPTS else scene, seed)
        model = task.model(assets, droid_mount=True)
        model.vis.quality.offsamples = 0
        super().__init__(task, model, home=RESET)
        self.name = name
        self.initial = self.data.body("object").xpos.copy()
        self.contacts = 0
        self.held = 0
        self.contact_run = 0
        self.lift_run = 0
        self.reach_run = 0
        self.hover = 0
        self.peak = self.initial[2]
        self.dist = float("inf")

    def step(self, action):
        super().step(action)
        obj = self.data.body("object")
        self.dist = min(self.dist, np.linalg.norm(self.data.site("rq_pinch").xpos - obj.xpos))
        self.peak = max(self.peak, obj.xpos[2])
        if self.name in PROMPTS:
            return
        contact = any(
            c.dist <= 0
            and obj.id in self.model.geom_bodyid[c.geom]
            and any("pad" in self.names[i] for i in self.model.geom_bodyid[c.geom])
            for c in self.data.contact
        )
        self.contact_run = self.contact_run + 1 if contact else 0
        self.lift_run = self.lift_run + 1 if contact and obj.xpos[2] > self.initial[2] + 0.05 else 0
        self.contacts = max(self.contacts, self.contact_run)
        self.held = max(self.held, self.lift_run)
        delta = self.data.site("rq_pinch").xpos - obj.xpos
        above = np.linalg.norm(delta[:2]) <= 0.04 and 0.02 <= delta[2] <= 0.08
        self.reach_run = self.reach_run + 1 if above else 0
        self.hover = max(self.hover, self.reach_run)

    def finish(self, path, rejection=None):
        result = super().finish(path, rejection)
        result.update(
            peak_z=float(self.peak),
            min_distance=float(self.dist) if np.isfinite(self.dist) else None,
        )
        if self.name in PROMPTS:
            return result
        end = self.data.body("object").xpos

        def distance(p):
            return np.linalg.norm(p[:2] - self.task.goal[:2])

        progress = distance(self.initial) - distance(end)
        reached = bool(
            {
                "touch": self.contacts >= 5,
                "lift": self.held >= 25,
                "lift_mug": self.held >= 25,
                "reach": self.hover >= 25,
                "topple": self.contacts > 0
                and abs(self.data.body("object").xmat[8]) < 0.3
                and end[2] > 0.01,
                "push": self.contacts > 0
                and progress >= 0.10
                and self.peak < 0.06
                and end[2] > 0.01,
            }[self.name]
        )
        reason = result["reason"]
        if reason in (None, "task goal"):
            reason = None if reached else "task goal"
        return dict(
            result,
            success=reason is None,
            reason=reason,
            reached=reached,
            contact_ticks=self.contacts,
            lift_ticks=self.held,
            hover_ticks=self.hover,
            progress_m=float(progress),
        )


def evaluate(args):
    import jax
    import jax.numpy as jnp
    import mujoco as mj
    from dataset import BASE, INITIALIZATION, Codec, batch
    from flax import nnx
    from openpi.models import model, pi0_fast

    if INITIALIZATION != "pi0_fast_droid":
        raise ValueError("Use a pi0_fast_droid experiment root")
    checkpoint = BASE
    if args.run:
        checkpoint = Path("runs") / args.run
        manifest = json.loads((checkpoint / "manifest.json").read_text())
        if (
            not (checkpoint / "complete").exists()
            or manifest["initialization"] != INITIALIZATION
            or manifest.get("protocol") != "droid"
            or len(manifest["seeds"]) != 1
        ):
            raise ValueError("Expected a complete DROID single-task fine-tune")
    directory = args.output / (args.run or "untuned") / f"{args.task}-{args.start}"
    directory.mkdir(exist_ok=False, parents=True)
    config = pi0_fast.Pi0FASTConfig(action_dim=8, action_horizon=HORIZON, max_token_len=LENGTH)
    net = config.load(
        model.restore_params(checkpoint / "params", dtype=jnp.float32), remove_extra_params=False
    )
    graph, params = nnx.split(net)
    codec = Codec(stats_path=BASE / "assets/droid/norm_stats.json", length=LENGTH)

    @jax.jit
    def predict(p, obs, key, temperature):
        return nnx.merge(graph, p).sample_actions(key, obs, temperature=temperature)

    assets = fetch_assets(Path("work/assets"))
    with ExitStack() as stack:
        trials = []
        for i in range(args.trials):
            seed = args.start + i
            ep = Probe(args.task, seed, assets)
            renderer = stack.enter_context(mj.Renderer(ep.model, height=HEIGHT, width=WIDTH))
            trials.append((ep, renderer))
        labels = [args.rig or ("right" if i % 2 == 0 else "left") for i in range(args.trials)]
        errors = [None] * len(trials)
        retries = [[] for _ in trials]
        for step in range(0, args.seconds * HZ, CHUNK):
            active = [i for i, err in enumerate(errors) if err is None]
            if not active:
                break
            inputs = {}
            for i in active:
                ep, r = trials[i]
                mj.mj_forward(ep.model, ep.data)
                views = tuple(map(pad, RIGS[labels[i]].views(r, ep.data)))
                inputs[i] = codec.example(PROBES[args.task], views, state(ep.data.qpos))

            def draw(indices, attempt, temperature):
                obs = batch(
                    (inputs[indices[i % len(indices)]] for i in range(len(trials))), droid=True
                )
                key = jax.random.fold_in(jax.random.key(step), attempt)
                return np.asarray(predict(params, obs, key, temperature))[: len(indices)]

            for i, (actions, attempts) in sample_chunks(active, draw, codec.decode).items():
                if attempts:
                    retries[i].append(
                        dict(step=step, resamples=attempts, recovered=actions is not None)
                    )
                if actions is None:
                    errors[i] = "FAST retries exhausted"
                    continue
                try:
                    track(trials[i][0], actions[: min(CHUNK, args.seconds * HZ - step)], step)
                except RejectedRollout as error:
                    errors[i] = str(error)
            if step % 80 == 0:
                print(step, len(active), trials[0][0].data.site("rq_pinch").xpos, flush=True)
        results = []
        for i, (ep, _) in enumerate(trials):
            seed = args.start + i
            row = ep.finish(directory / f"{seed}.npz", errors[i])
            results.append(
                dict(
                    seed=seed,
                    task=args.task,
                    rig=labels[i],
                    prompt=PROBES[args.task],
                    checkpoint=args.run or INITIALIZATION,
                    seconds_budget=args.seconds,
                    decode_retries=retries[i],
                    **row,
                )
            )
        (directory / "results.json").write_text(json.dumps(results, allow_nan=False, indent=2))
        print(args.task, sum(r["success"] for r in results), "/", len(results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=PROBES)
    p.add_argument("--run")
    p.add_argument("--output", type=Path, default=Path("retention"))
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--seconds", type=int, default=30)
    p.add_argument("--start", type=int, default=10000)
    p.add_argument("--rig", choices=RIGS)
    args = p.parse_args()
    if args.trials <= 0 or args.seconds <= 0:
        p.error("trials and seconds must be positive")
    evaluate(args)
