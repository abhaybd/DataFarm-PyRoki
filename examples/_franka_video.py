"""Synchronized normal-speed comparison from recorded MuJoCo joint states."""

import json

import imageio.v3 as iio
import mujoco
import numpy as np
from _franka_assets import VERSION
from _franka_tasks import Task
from _pick_place_scene import fetch_assets
from _pick_place_simulation import _font
from PIL import Image, ImageDraw

WIDTH, HEIGHT = 640, 456
FPS = 25
TITLES = {
    "block": "Place the block on the disc",
    "bowl": "Drop the brick into the bowl",
    "open_drawer": "Open the drawer",
    "close_drawer": "Close the drawer",
    "open_microwave": "Open the microwave",
    "close_microwave": "Close the microwave",
    "mug": "Hang the mug",
}
LABELS = {"ocbench": "OCBench-style", "datafarm": "DATAFARM", "tamp": "Raw TAMP"}
COLORS = {"ocbench": "#ffbc68", "datafarm": "#53dfcd", "tamp": "#a9bbef"}
LABELS["datafarm_tiptop"] = "DATAFARM (upstream)"
COLORS["datafarm_tiptop"] = "#f3a6cd"


def method_label(method, methods):
    if method == "datafarm" and "datafarm_tiptop" in methods:
        return "DATAFARM (modified)"
    return LABELS[method]


def camera(task, time):
    """Start wide and move both cameras in together for manipulation."""
    cam = mujoco.MjvCamera()
    azimuth = 148
    center = np.array([0.46, 0, 0.14])
    distance = 0.89
    if task.hinge:
        azimuth = 48
        center = (task.handle(0).xyz + task.handle(1).xyz) / 2 + [0.075, 0, 0.055]
        distance = 0.89
    elif task.articulated:
        azimuth = 138
        center = np.array([task.start[0], 0.115, 0.204])
        distance = 0.98
    elif task.name == "mug":
        azimuth = -38
        center[2] = 0.18
        distance = 1.01
    blend = np.clip((time - 0.4) / 2.2, 0, 1)
    blend = blend * blend * (3 - 2 * blend)
    cam.lookat[:] = (1 - blend) * np.array([0.23, 0, 0.35]) + blend * center
    cam.distance = 1.34 * (1 - blend) + distance * blend
    cam.azimuth, cam.elevation = azimuth, -27
    return cam


def status(row):
    if row["success"]:
        return "Passed"
    if row.get("seconds") == 0:
        return "Plan rejected"
    if row["reason"] == "task goal" and row.get("threaded") and row["supported"]:
        return "Below height threshold"
    return f"Failed · {row['reason']}"


def compare(root, assets, name, seed, methods):
    task = Task.sample(name, seed)
    model = task.model(assets)
    model.vis.quality.shadowsize = 1024
    model.vis.quality.offsamples = 2
    model.light_diffuse[:] *= 0.75
    data = mujoco.MjData(model)
    rows = []
    for method in methods:
        folder = root / name / str(seed) / method
        row = json.loads((folder / "result.json").read_text())
        if row.get("assets") != VERSION:
            raise ValueError("Replay requires episodes from the current object pack")
        with np.load(folder / "trajectory.npz") as record:
            row["states"] = record["qpos"]
            row["dt"] = float(record["dt"])
        rows.append(row)
    duration = max(r["seconds"] for r in rows)
    output = root / "videos" / f"{name}-{seed}.mp4"
    output.parent.mkdir(exist_ok=True)
    title, label, small = _font(25), _font(22), _font(17)
    width = WIDTH * len(methods)
    with (
        mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer,
        iio.imopen(output, "w", plugin="pyav") as writer,
    ):
        writer.init_video_stream("libx264", fps=FPS, pixel_format="yuv420p")
        for frame in range(int(np.ceil(duration * FPS)) + FPS):
            time = frame / FPS
            canvas = Image.new("RGB", (width, HEIGHT + 120), "#0c1723")
            draw = ImageDraw.Draw(canvas)
            draw.text((22, 25), TITLES[name], font=title, fill="white", anchor="lm")
            draw.text(
                (width - 22, 25),
                f"FRANKA    /    SEED {seed:02d}    /    1×",
                font=small,
                anchor="rm",
                fill="#b0c5d7",
            )
            for index, row in enumerate(rows):
                t = min(time, row["seconds"])
                states = row["states"]
                if (
                    "image" not in row
                    or time <= row["seconds"] + 1 / FPS
                    or (row["seconds"] == 0 and time < 2.7)
                ):
                    data.qpos[:] = states[min(round(t / row["dt"]), len(states) - 1)]
                    mujoco.mj_forward(model, data)
                    renderer.update_scene(data, camera(task, time if row["seconds"] == 0 else t))
                    row["image"] = Image.fromarray(renderer.render())
                x = index * WIDTH
                canvas.paste(row["image"], (x, 52))
                method = row["method"]
                accent = COLORS[method]
                draw.text(
                    (x + 22, HEIGHT + 87),
                    method_label(method, methods),
                    fill=accent,
                    font=label,
                    anchor="lm",
                )
                if time >= row["seconds"]:
                    draw.text(
                        (x + WIDTH - 22, HEIGHT + 87),
                        status(row),
                        anchor="rm",
                        font=small,
                        fill="#a5efbf" if row["success"] else "#ffa89e",
                    )
                else:
                    draw.text(
                        (x + WIDTH - 22, HEIGHT + 87),
                        f"{t:04.1f} / {row['seconds']:.1f} s",
                        anchor="rm",
                        font=small,
                        fill="white",
                    )
                progress = t / row["seconds"] if row["seconds"] else 1
                draw.rectangle(
                    (x, HEIGHT + 52, x + round(WIDTH * progress), HEIGHT + 56), fill=accent
                )
                if index:
                    draw.line((x, 52, x, HEIGHT + 120), fill="#0c1723", width=3)
            writer.write_frame(np.asarray(canvas))
    print(output, flush=True)


def render(args):
    assets = fetch_assets(args.asset_cache)
    for name in args.tasks:
        compare(args.output, assets, name, args.start, args.methods)
