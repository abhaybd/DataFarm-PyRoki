"""Generate DROID demonstrations, verify 15 Hz execution, then render matched seeds."""

import argparse
import io
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np
from _franka_rollout import DT, Episode, RejectedRollout
from _franka_tasks import Task
from _pick_place_scene import fetch_assets
from droid_sim import HEIGHT, RESET, RIGS, WIDTH, pad, track
from franka_benchmark import read_result, run_trial
from PIL import Image
from study import DROID_ROOT, HZ, METHODS, OBS_STRIDE, PROMPTS, state

ROOT = Path("work/droid-traces")
REPLAY = Path("work/droid-replay")


def generate(method, task, first, stop):
    assets = fetch_assets(Path("work/assets"))
    planners = {}
    for seed in range(first, stop):
        scene = Task.sample(task, seed)
        model = scene.model(assets, droid_mount=True)
        run_trial(ROOT, scene, seed, method, model, planners, droid=True)


def eligible(result, allow_tracking=False):
    """Only matched ablations allow a tracking flag on an otherwise valid opening."""
    return result["success"] or (
        allow_tracking
        and result["reason"] == "joint tracking"
        and result["reached"]
        and not result["penetration_m"]
        and result["violation_rad"] <= 0.002
    )


def replay(method, task, seed, *, root=ROOT, destination=REPLAY, allow_tracking=False):
    """Sample each interval's mean joint target and convert it to a measured-state delta."""
    scene = Task.sample(task, seed)
    path = destination / task / str(seed) / method
    path.mkdir(parents=True, exist_ok=False)
    original = read_result(root, task, seed, method, droid=True)
    result = original
    if eligible(original, allow_tracking):
        with np.load(root / task / str(seed) / method / "trajectory.npz") as trace:
            assert float(trace["dt"]) == DT
            ctrl = trace["ctrl"]
        episode = Episode(
            scene, scene.model(fetch_assets(Path("work/assets")), droid_mount=True), home=RESET
        )
        actions = []
        ticks = np.rint(np.arange(int(len(ctrl) * DT * HZ) + 1) / (DT * HZ)).astype(int)
        rejection = None
        for i, (a, b) in enumerate(zip(ticks[:-1], ticks[1:], strict=True)):
            command = ctrl[a:b].mean(axis=0)
            arm = np.clip((command[:7] - episode.data.qpos[:7]) / 0.2, -1, 1)
            action = np.r_[arm, float(command[7] > 127.5)].astype("f")
            actions.append(action)
            try:
                track(episode, action[None], i)
            except RejectedRollout as exc:
                rejection = str(exc)
                break
        result = episode.finish(path / "trajectory.npz", rejection)
        if eligible(result, allow_tracking):
            np.savez(path / "targets.npz", ticks=ticks[:-1], actions=np.array(actions))
    print("Replay", method, task, seed, result["success"], result["reason"], flush=True)
    (path / "result.json").write_text(json.dumps(result, allow_nan=False))


def matched(task, count, methods=METHODS):
    """Require a complete prefix and match the scene and rig across methods."""
    seeds = []
    for seed in range(350):
        # A rejected attempt eliminates the seed for all later generators.
        rows = (
            json.loads((REPLAY / task / str(seed) / m / "result.json").read_text()) for m in methods
        )
        if all(row["success"] for row in rows):
            seeds.append(seed)
            if len(seeds) == count:
                return seeds
    raise ValueError("Too few successful replays")


def render(method, task, first, stop, *, seeds=None):
    if seeds is None:
        seeds = matched(task, stop)
    for index, seed in enumerate(seeds[first:stop], first):
        source = REPLAY / task / str(seed) / method
        path = DROID_ROOT / method / task / f"{index:03}.npz"
        path.parent.mkdir(exist_ok=True, parents=True)
        rig = "right" if index % 2 == 0 else "left"
        if path.exists():
            with np.load(path) as saved:
                if int(saved["seed"]) != seed or str(saved["rig"]) != rig:
                    raise ValueError(f"Stale DROID data in {path}")
            continue
        with (
            np.load(source / "trajectory.npz") as trace,
            np.load(source / "targets.npz") as targets,
        ):
            q = trace["qpos"][targets["ticks"]]
            actions = targets["actions"]
        model = Task.sample(task, seed).model(fetch_assets(Path("work/assets")), droid_mount=True)
        model.vis.quality.offsamples = 0
        data = mj.MjData(model)
        buf = io.BytesIO()
        ends = [0]
        with mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
            for pose in q[::OBS_STRIDE]:
                data.qpos[:] = pose
                mj.mj_forward(model, data)
                views = RIGS[rig].views(renderer, data)
                rgb = np.hstack([pad(view) for view in views])
                Image.fromarray(rgb).save(buf, format="JPEG", quality=95)
                ends.append(buf.tell())
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(
            tmp,
            seed=seed,
            rig=rig,
            states=state(q).astype("f"),
            actions=actions,
            ends=ends,
            frames=np.frombuffer(buf.getbuffer(), np.uint8),
        )
        tmp.replace(path)
        print(path, seed, rig, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("generate", "replay", "render"))
    p.add_argument("method", choices=METHODS)
    p.add_argument("task", choices=PROMPTS)
    p.add_argument("first", type=int)
    p.add_argument("stop", type=int)
    a = p.parse_args()
    if not 0 <= a.first < a.stop <= 350:
        p.error("Expected 0 <= first < stop <= 350")
    if a.action == "replay":
        for i in range(a.first, a.stop):
            replay(a.method, a.task, i)
    else:
        (generate if a.action == "generate" else render)(a.method, a.task, a.first, a.stop)
