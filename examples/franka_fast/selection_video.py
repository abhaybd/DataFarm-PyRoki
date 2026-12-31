"""Replay representative pairs from the low and high action NLL training sets."""

import argparse
import csv
import json
from pathlib import Path

import imageio.v3 as iio
import mujoco as mj
import numpy as np
from _franka_tasks import Task
from _pick_place_scene import fetch_assets
from droid_sim import RIGS
from PIL import Image, ImageDraw, ImageFont
from selection import OUT
from selection_data import ROOT, TASKS
from study import HZ

FPS = 25
TITLES = {"block": "Block onto disc", "open_microwave": "Microwave opening"}
COLORS = ("#65e4cc", "#ffab72")


def pairs(task):
    """Choose one shared scene per rig near both groups' typical NLL and duration."""
    with (OUT / task / "selected.csv").open() as f:
        rows = list(csv.DictReader(f))
    groups = [{int(r["index"]): r for r in rows if r["arm"] == a} for a in ("low", "high")]
    if any(g.keys() != set(range(50)) for g in groups):
        raise ValueError("Expected 50 matched scenes")
    scenes = [(groups[0][i], groups[1][i]) for i in range(50)]
    features = np.array(
        [[float(r[k]) for r in scene for k in ("token", "seconds")] for scene in scenes]
    )
    z = (features - np.median(features, axis=0)) / features.std(axis=0)
    distance = np.sum(z**2, axis=1)
    for rig in ("right", "left"):
        eligible = [i for i, pair in enumerate(scenes) if all(r["rig"] == rig for r in pair)]
        yield scenes[min(eligible, key=distance.__getitem__)]


def trace(row):
    path = ROOT / row["task"] / row["index"] / f"{int(row['candidate']):02}.npz"
    with np.load(path) as f:
        record = json.loads(str(f["record"]))
        for key in ("task", "index", "seed", "candidate", "attempt", "steps"):
            if str(record[key]) != row[key]:
                raise ValueError(f"Unexpected {key} in {path}")
        return f["qpos"], float(f["dt"]), f["actions"][:, 7]


def render_pair(writer, task, pair, wide):
    seed, rig = int(pair[0]["seed"]), pair[0]["rig"]
    traces = [trace(r) for r in pair]
    if pair[0]["seed"] != pair[1]["seed"] or not np.array_equal(traces[0][0][0], traces[1][0][0]):
        raise ValueError("Different initial scenes")
    print(task, seed, rig, [(r["candidate"], r["token"]) for r in pair], flush=True)
    model = Task.sample(task, seed).model(fetch_assets(Path("work/assets")), droid_mount=True)
    model.vis.quality.offsamples = 0
    data = mj.MjData(model)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 24)
    text = ImageFont.truetype("DejaVuSans.ttf", 20)
    small = ImageFont.truetype("DejaVuSans.ttf", 17)
    camera = mj.MjvCamera()
    camera.lookat[:] = [0.31, 0, 0.33]
    camera.distance, camera.elevation, camera.azimuth = 1.62, -19, 64
    template = Image.new("RGB", (1288, 512 if wide else 878), "#101b2a")
    draw = ImageDraw.Draw(template)
    draw.text((18, 13), TITLES[task], font=bold, fill="white")
    draw.text(
        (1270, 16),
        f"Scene {seed}    /    {rig.capitalize()} rig    /    Real time",
        anchor="ra",
        font=text,
        fill="#c6d4e4",
    )
    for i, row in enumerate(pair):
        x = 648 * i
        draw.text((x + 18, 59), row["arm"].title() + " NLL", font=bold, fill=COLORS[i])
        draw.text(
            (x + 622, 62),
            f"{float(row['token']):.3f} nats per FAST token",
            anchor="ra",
            font=text,
            fill="white",
        )
    length = max(len(g) for _, _, g in traces) / HZ
    with mj.Renderer(model, height=360, width=640) as renderer:
        for frame in range(int(np.ceil(length * FPS))):
            t = frame / FPS
            canvas = template.copy()
            draw = ImageDraw.Draw(canvas)
            for i, (q, dt, grip) in enumerate(traces):
                x, end = 648 * i, len(grip) / HZ
                elapsed = min(t, end)
                data.qpos[:] = q[round(elapsed / dt)]
                mj.mj_forward(model, data)
                if wide:
                    renderer.update_scene(data, camera=camera)
                    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
                    canvas.paste(Image.fromarray(renderer.render()), (x, 104))
                else:
                    views = RIGS[rig].views(renderer, data)
                    for y, view, label in zip(
                        (104, 470),
                        views,
                        ("ZED 2   /   Exterior", "ZED Mini   /   Wrist"),
                        strict=True,
                    ):
                        canvas.paste(Image.fromarray(view), (x, y))
                        draw.rounded_rectangle((x + 12, y + 12, x + 182, y + 42), 5, fill="#101b2a")
                        draw.text((x + 22, y + 16), label, font=small, fill="white")
                draw.rectangle((x, 98, x + 639, 103), fill="#364960")
                draw.rectangle((x, 98, x + int(639 * elapsed / end), 103), fill=COLORS[i])
                closed = grip[min(int(t * HZ), len(grip) - 1)] > 0.5
                command = "Close" if closed else "Open"
                status = "Finished" if t >= end else f"Gripper command    /    {command}"
                if wide:
                    status = f"Joint 7    {data.qpos[6]:+.2f} rad     /     {command}"
                draw.text((x + 18, canvas.height - 38), status, font=text, fill=COLORS[i])
                draw.text(
                    (x + 622, canvas.height - 38),
                    f"{elapsed:4.1f} / {end:.1f} s",
                    anchor="ra",
                    font=text,
                    fill="white",
                )
            writer.write_frame(np.asarray(canvas))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("work/selection/videos"))
    parser.add_argument("--wide", action="store_true", help="Show the whole arm and joint 7")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for task in TASKS:
        suffix = "-wide" if args.wide else ""
        with iio.imopen(args.output / f"{task}{suffix}.mp4", "w", plugin="pyav") as writer:
            writer.init_video_stream("libx264", fps=FPS, pixel_format="yuv420p")
            for pair in pairs(task):
                render_pair(writer, task, pair, args.wide)
