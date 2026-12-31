"""Replay common training scenes in real simulation time at 4× speed."""

import argparse
from pathlib import Path

import imageio.v3 as iio
import mujoco as mj
import numpy as np
from _franka_tasks import Task
from _pick_place_scene import fetch_assets
from droid_sim import RIGS
from PIL import Image, ImageDraw, ImageFont
from study import PROMPTS


def video(root, task, seed, rig, output):
    model = Task.sample(task, seed).model(fetch_assets(Path("work/assets")), droid_mount=True)
    model.vis.quality.offsamples = 0
    data = mj.MjData(model)
    traces = []
    methods = {"datafarm": "JAX port", "original": "Upstream · cuTAMP"}
    if task == "open_microwave":
        methods.update(original="Upstream · pose goals", original_js="Upstream · joint goals")
    for m, name in methods.items():
        source = root / "port" if m == "datafarm" else root
        folder = source / "droid-replay" / task / str(seed) / m
        with np.load(folder / "trajectory.npz") as trace, np.load(folder / "targets.npz") as labels:
            traces.append((name, trace["qpos"], float(trace["dt"]), len(labels["actions"]) / 15))
    length = max(t[-1] for t in traces)
    font = ImageFont.truetype("DejaVuSans.ttf", 18)
    small = ImageFont.truetype("DejaVuSans.ttf", 16)
    with (
        mj.Renderer(model, height=270, width=480) as renderer,
        iio.imopen(output, "w", plugin="pyav") as writer,
    ):
        writer.init_video_stream("libx264", fps=25, pixel_format="yuv420p")
        for frame in range(round(length / 0.16) + 14):
            time = min(frame * 0.16, length)
            canvas = Image.new("RGB", (960, 58 + 310 * len(traces)), "#0e1926")
            draw = ImageDraw.Draw(canvas)
            draw.text(
                (16, 16),
                PROMPTS[task].capitalize() + "   /   Demonstrations",
                font=font,
                fill="white",
            )
            draw.text(
                (944, 16),
                f"Scene {seed}   /   {time:4.1f} s   /   4×",
                anchor="ra",
                font=font,
                fill="#abcfe5",
            )
            for i, (name, q, dt, end) in enumerate(traces):
                y = 54 + i * 310
                data.qpos[:] = q[min(len(q) - 1, round(min(time, end) / dt))]
                mj.mj_forward(model, data)
                views = RIGS[rig].views(renderer, data)
                canvas.paste(Image.fromarray(np.hstack(views)), (0, y))
                draw.text((16, y + 280), name + "   /   ZED 2 exterior", font=small, fill="white")
                draw.text((496, y + 280), "ZED Mini wrist", font=small, fill="#abcfe5")
                draw.text(
                    (944, y + 280),
                    f"{min(time, end):4.1f} / {end:.1f} s",
                    anchor="ra",
                    font=small,
                    fill="#9befc3" if time >= end else "#abcfe5",
                )
            writer.write_frame(np.asarray(canvas))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("work/original"))
    p.add_argument("task", choices=("open_microwave", "block"))
    p.add_argument("seed", type=int)
    p.add_argument("--rig", choices=RIGS, default="right")
    p.add_argument("output", type=Path)
    video(**vars(p.parse_args()))
