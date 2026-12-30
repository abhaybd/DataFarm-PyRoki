"""Screen untuned π₀-FAST-DROID or measure a held-out task after single-task tuning."""

import argparse
import copy
import json
import xml.etree.ElementTree as ET
from contextlib import ExitStack
from pathlib import Path

import mujoco as mj
import numpy as np
from _franka_objects import vector
from _franka_rollout import Episode, RejectedRollout
from _franka_tasks import Task
from _pick_place_scene import fetch_assets
from droid_sim import CHUNK, HEIGHT, RESET, RIGS, WIDTH, pad, track
from policy_score import score_trace
from regularization import MIXES, interpolate, merge_adapters, soup_name
from scipy.spatial.transform import Rotation
from study import HORIZON, HZ, PROMPTS, sample_chunks, state

PROBES = {
    **PROMPTS,
    "tabletop": "pick up the red block and put it in the bowl",
    "beside_bowl": "put the red brick next to the bowl",
    "beside_tabletop": "pick up the red block and put it next to the bowl",
    "lift": "pick up the red block",
    "push": "push the red block towards the green circle",
    "touch": "touch the red block with the gripper",
    "reach": "move the gripper just above the red block",
    "lift_mug": "pick up the mug",
    "topple": "knock over the mug",
    "front_drawer": "open the top drawer",
    "topple_block": "knock over the red block",
    "move_block": "move the red block to another spot on the table",
    "slide_mug": "slide the mug across the table",
    # Counterfactual prompts retain the original event detector and geometry.
    "topple_control": "pick up the red block",
    "reach_control": "move the gripper just above the green circle",
    "two_red": "move the gripper just above the red block",
    "two_blue": "move the gripper just above the blue block",
}
EVENTS = {
    "beside_tabletop": "tabletop",
    "beside_bowl": "bowl",
    "topple_control": "topple_block",
    "reach_control": "reach",
}
LENGTH = 250


class Probe(Episode):
    def __init__(self, name, seed, assets):
        name = EVENTS.get(name, name)
        scene = "mug" if name in ("lift_mug", "topple", "slide_mug") else "block"
        if name == "front_drawer":
            scene = "open_drawer"
        if name == "tabletop":
            from droid_table import tabletop

            task, xml = tabletop(seed, assets)
        else:
            task = Task.sample(name if name in PROMPTS else scene, seed)
            xml = task.scene(assets, droid_mount=True)
        self.colors = {}
        self.runs = {}
        self.first = None
        if name in ("two_red", "two_blue"):
            # Swap colors independently of the camera side. Both prompts run
            # on the same geometry. Only the first sustained reach counts.
            world = xml.find("worldbody")
            world.remove(world.find("geom[@type='cylinder']"))
            original = world.find("body[@name='object']")
            other = copy.deepcopy(original)
            other.set("name", "second_block")
            other.set("pos", vector([*task.goal[:2], task.start[2]]))
            world.append(other)
            red, blue = (original, other) if seed // 2 % 2 == 0 else (other, original)
            blue.find("geom").set("rgba", "0.10 0.35 0.94 1")
            self.colors = {red.get("name"): "red", blue.get("name"): "blue"}
            self.runs = dict.fromkeys(self.colors, 0)
        if name == "front_drawer":
            # Rotate the entire LIBERO cabinet about the original closed handle.
            base = xml.find(".//body[@name='base']")
            turn = Rotation.from_euler("z", -np.pi / 2)
            rotation = Rotation.from_quat(np.fromstring(base.get("quat"), sep=" ")[[1, 2, 3, 0]])
            offset = np.fromstring(base.get("pos"), sep=" ") - task.start
            base.set("pos", vector(task.start + turn.apply(offset)))
            base.set("quat", vector((turn * rotation).as_quat()[[3, 0, 1, 2]]))
        if name == "topple_block":
            body = xml.find(".//body[@name='object']")
            body.set("pos", vector(task.start + [0, 0, 0.06]))
            body.find("geom").set("size", "0.02 0.02 0.08")
            body.find("geom").set("mass", "0.16")
        model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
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
        if self.name in PROMPTS or self.name in ("front_drawer", "tabletop"):
            return
        if self.colors:
            if self.first is None:
                for body, color in self.colors.items():
                    delta = self.data.site("rq_pinch").xpos - self.data.body(body).xpos
                    above = np.linalg.norm(delta[:2]) <= 0.04 and 0.02 <= delta[2] <= 0.08
                    self.runs[body] = self.runs[body] + 1 if above else 0
                hits = [c for b, c in self.colors.items() if self.runs[b] >= 25]
                if hits:
                    self.first = hits[0] if len(hits) == 1 else "tie"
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
        if self.name in PROMPTS or self.name in ("front_drawer", "tabletop"):
            return result
        end = self.data.body("object").xpos

        def distance(p):
            return np.linalg.norm(p[:2] - self.task.goal[:2])

        progress = distance(self.initial) - distance(end)
        tipped = abs(self.data.body("object").xmat[8]) < 0.3
        moved = np.linalg.norm(end[:2] - self.initial[:2]) >= 0.10
        reached = bool(
            {
                "touch": self.contacts >= 5,
                "lift": self.held >= 25,
                "lift_mug": self.held >= 25,
                "reach": self.hover >= 25,
                "two_red": self.first == "red",
                "two_blue": self.first == "blue",
                "topple": self.contacts > 0 and tipped and end[2] > 0.01,
                "topple_block": self.contacts > 0 and tipped and 0.01 < end[2] < 0.04,
                "move_block": self.contacts > 0 and moved and 0.01 < end[2] < 0.04,
                "slide_mug": self.contacts > 0
                and moved
                and self.peak < 0.08
                and end[2] > 0.01
                and self.data.body("object").xmat[8] > 0.9,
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
            first_color=self.first,
            progress_m=float(progress),
        )


def evaluate(args):
    import jax
    import jax.numpy as jnp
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
    run = soup_name(args.run, args.mix) if args.mix is not None else args.run
    directory = args.output / (run or "untuned") / f"{args.task}-{args.start}"
    directory.mkdir(exist_ok=False, parents=True)
    config = pi0_fast.Pi0FASTConfig(action_dim=8, action_horizon=HORIZON, max_token_len=LENGTH)
    if args.run and "lora_rank" in manifest:
        if args.mix is not None or manifest["lora_alpha"] != manifest["lora_rank"]:
            raise ValueError("Expected an unscaled adapter without additional mixing")
        weights = model.restore_params(BASE / "params", dtype=jnp.float32)
        with np.load(checkpoint / "adapters.npz") as factors:
            weights = merge_adapters(weights, jax.device_put(dict(factors)), manifest["lora_rank"])
    else:
        weights = model.restore_params(checkpoint / "params", dtype=jnp.float32)
    if args.mix is not None:
        weights = interpolate(
            model.restore_params(BASE / "params", dtype=jnp.float32), weights, args.mix
        )
    net = config.load(weights, remove_extra_params=False)
    del weights
    graph, params = nnx.split(net)
    codec = Codec(stats_path=BASE / "assets/droid/norm_stats.json", length=LENGTH)

    @jax.jit
    def predict(p, obs, key, temperature):
        return nnx.merge(graph, p).sample_actions(key, obs, temperature=temperature)

    assets = fetch_assets(Path("work/assets"))
    engine = None
    if args.renderer == "filament":
        from droid_filament import Filament

        if args.task in ("two_red", "two_blue"):
            raise ValueError("Shared Filament geometry requires constant materials across seeds")
        engine = Filament(args.scale)
    with ExitStack() as stack:
        trials = []
        for i in range(args.trials):
            seed = args.start + i
            ep = Probe(args.task, seed, assets)
            if args.hybrid:
                from droid_impedance import Hybrid

                ep.substep = Hybrid(ep.model)
            renderer = (
                # Only transforms vary across resets. Reuse uploaded meshes, lights
                # and textures. ModelScene.update reads each trial's geom poses.
                (trials[0][1] if trials else engine.scene(ep.model))
                if engine
                else stack.enter_context(
                    mj.Renderer(ep.model, height=HEIGHT * args.scale, width=WIDTH * args.scale)
                )
            )
            trials.append((ep, renderer))
        labels = [args.rig or ("right" if i % 2 == 0 else "left") for i in range(args.trials)]
        errors = [None] * len(trials)
        retries = [[] for _ in trials]
        for step in range(0, args.seconds * HZ, args.chunk):
            active = [i for i, err in enumerate(errors) if err is None]
            if not active:
                break
            inputs = {}
            for i in active:
                ep, r = trials[i]
                mj.mj_forward(ep.model, ep.data)
                rig = RIGS[labels[i]]
                pair = engine.views(r, ep.data, rig) if engine else rig.views(r, ep.data)
                views = tuple(map(pad, pair))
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
                    track(trials[i][0], actions[: min(args.chunk, args.seconds * HZ - step)], step)
                except RejectedRollout as error:
                    errors[i] = str(error)
            if step % 80 == 0:
                print(step, len(active), trials[0][0].data.site("rq_pinch").xpos, flush=True)
        results = []
        for i, (ep, _) in enumerate(trials):
            seed = args.start + i
            path = directory / f"{seed}.npz"
            row = ep.finish(path, errors[i])
            row.update(score_trace(path, row, args.task, episode=ep, chunk=args.chunk))
            results.append(
                dict(
                    seed=seed,
                    task=args.task,
                    rig=labels[i],
                    prompt=PROBES[args.task],
                    checkpoint=run or INITIALIZATION,
                    mix=args.mix,
                    seconds_budget=args.seconds,
                    renderer=args.renderer,
                    chunk=args.chunk,
                    hybrid=args.hybrid,
                    resolution=[WIDTH * args.scale, HEIGHT * args.scale],
                    mujoco=mj.__version__,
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
    p.add_argument("--mix", type=float, choices=MIXES, help="Fine-tuned weight fraction")
    p.add_argument("--output", type=Path, default=Path("retention"))
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--seconds", type=int, default=30)
    p.add_argument("--start", type=int, default=10000)
    p.add_argument("--hybrid", action="store_true")
    p.add_argument("--chunk", type=int, choices=range(1, HORIZON + 1), default=CHUNK)
    p.add_argument("--scale", type=int, default=1, choices=(1, 2, 4))
    p.add_argument("--renderer", choices=("classic", "filament"), default="classic")
    p.add_argument("--rig", choices=RIGS)
    args = p.parse_args()
    if args.trials <= 0 or args.seconds <= 0:
        p.error("trials and seconds must be positive")
    evaluate(args)
