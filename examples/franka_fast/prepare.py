"""Render fixed exterior and hand-mounted views from accepted simulator states."""

import argparse
import io
import os
from pathlib import Path

import mujoco as mj
import numpy as np
from _franka_tasks import Task
from _pick_place_scene import fetch_assets
from franka_benchmark import read_result
from PIL import Image
from study import METHODS, OBS_STRIDE, PROMPTS, ROOT, TIMING_METHODS, controls


def views(renderer, data):
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = (0.43, 0.04, 0.18)
    cam.distance, cam.azimuth, cam.elevation = 1.12, 53, -34
    renderer.update_scene(data, camera=cam)
    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
    exterior = renderer.render()
    site = data.site("rq_pinch")
    x, y, z = site.xmat.reshape(3, 3).T
    origin = site.xpos - 0.155 * z + 0.095 * x
    forward = 0.205 * z - 0.095 * x
    forward /= np.linalg.norm(forward)
    for eye in renderer.scene.camera:
        eye.pos[:] = origin
        eye.forward[:] = forward
        eye.up[:] = np.cross(y, forward)
        eye.frustum_top = eye.frustum_near * 0.80
        eye.frustum_bottom = -eye.frustum_top
    return np.concatenate((exterior, renderer.render()), axis=1)


def render(path, episode, task, seed):
    model = task.model(fetch_assets(Path("work/assets")))
    model.vis.quality.offsamples = 0
    data = mj.MjData(model)
    with np.load(episode) as trace:
        q = trace["qpos"]
        ticks, states, actions = controls(q, trace["ctrl"], float(trace["dt"]))
    buf = io.BytesIO()
    ends = [0]
    with mj.Renderer(model, height=224, width=224) as renderer:
        for tick in ticks[::OBS_STRIDE]:
            data.qpos[:] = q[tick]
            mj.mj_forward(model, data)
            Image.fromarray(views(renderer, data)).save(buf, format="JPEG", quality=95)
            ends.append(buf.tell())
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(
        tmp,
        seed=seed,
        states=states,
        actions=actions,
        ends=ends,
        frames=np.frombuffer(buf.getbuffer(), np.uint8),
    )
    tmp.replace(path)


def prepare(root, method, name, first, stop, *, timing_pairs=False):
    if timing_pairs and method not in TIMING_METHODS:
        raise ValueError("Expected a DATAFARM timing condition")
    target = ROOT / method / name
    target.mkdir(parents=True, exist_ok=True)
    index = 0
    for seed in range(1000 if timing_pairs else 350):
        directory = root / name / str(seed) / method
        if not (directory / "result.json").exists():
            raise ValueError(f"Missing attempt {directory}")
        if not read_result(root, name, seed, method)["success"]:
            continue
        if timing_pairs:
            other = next(m for m in TIMING_METHODS if m != method)
            if not read_result(root, name, seed, other)["success"]:
                continue
            if not (directory.parent / "geometry.npz").is_file():
                raise ValueError(f"Missing shared geometry for {name} seed {seed}")
        path = target / f"{index:03}.npz"
        if index >= first:
            if not path.exists():
                render(path, directory / "trajectory.npz", Task.sample(name, seed), seed)
                print(path, seed, flush=True)
            else:
                with np.load(path) as trace:
                    if trace["seed"] != seed:
                        raise ValueError(f"Stale episode {path}")
        index += 1
        if index == stop:
            return
    raise ValueError("Insufficient successful episodes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=(*METHODS, "datafarm_tiptop"))
    parser.add_argument("task", choices=PROMPTS)
    parser.add_argument("first", type=int)
    parser.add_argument("stop", type=int)
    parser.add_argument("--root", type=Path, default=Path("work/franka-assets"))
    parser.add_argument("--timing-pairs", action="store_true")
    a = parser.parse_args()
    prepare(a.root, a.method, a.task, a.first, a.stop, timing_pairs=a.timing_pairs)
