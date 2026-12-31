"""Show sample microwave demonstration windows in order of mean motion score."""

import csv
import gzip
from pathlib import Path

import imageio.v3 as iio
import mujoco as mj
import numpy as np
from _franka_tasks import Task
from _pick_place_scene import fetch_assets
from droid_sim import RIGS
from PIL import Image, ImageDraw, ImageFont
from style_rank import HZ, OUT, groups

NAMES = {
    "original_js": "Upstream DATAFARM · joint goals",
    "original": "Upstream DATAFARM · pose goals",
    "datafarm": "DATAFARM · JAX port",
    "ocbench": "OCBench",
    "tamp": "Raw TAMP",
}


def video(filename, best=False):
    task = "open_microwave"
    paths = {s: p for c, t, s, p in groups(Path("work")) if (c, t) == ("droid", task)}
    with gzip.open(OUT / "segments.csv.gz", "rt") as f:
        rows = [r for r in csv.DictReader(f) if r["cohort"] == "droid" and r["task"] == task]
    font = ImageFont.truetype("DejaVuSans.ttf", 23)
    small = ImageFont.truetype("DejaVuSans.ttf", 18)
    with iio.imopen(filename, "w", plugin="pyav") as writer:
        writer.init_video_stream("libx264", fps=HZ, pixel_format="yuv420p")
        examples = []
        for method, name in NAMES.items():
            group = sorted(
                (r for r in rows if r["method"] == method), key=lambda r: float(r["motion"])
            )
            mean = np.mean([float(r["motion"]) for r in group])
            examples.append((mean, name, group[0 if best else len(group) // 2]))
        for rank, (mean, name, r) in enumerate(sorted(examples), 1):
            seed, start, length = (int(r[k]) for k in ("seed", "start_frame", "frames"))
            model = Task.sample(task, seed).model(
                fetch_assets(Path("work/assets")), droid_mount=True
            )
            model.vis.quality.offsamples = 0
            data = mj.MjData(model)
            with np.load(paths[seed][r["method"]] / "trajectory.npz") as f:
                q, dt = f["qpos"], float(f["dt"])
            with mj.Renderer(model, height=360, width=640) as renderer:
                for frame in range(length):
                    t = (start + frame) / HZ
                    pos = t / dt
                    i = int(pos)
                    data.qpos[:] = q[i] + (q[i + 1] - q[i]) * (pos - i)
                    mj.mj_forward(model, data)
                    pair = RIGS["right"].views(renderer, data)
                    canvas = Image.new("RGB", (1280, 480), "#101b2c")
                    canvas.paste(Image.fromarray(np.hstack(pair)), (0, 62))
                    draw = ImageDraw.Draw(canvas)
                    draw.text((22, 16), f"{rank}   {name}", font=font, fill="white")
                    category = "Best" if best else "Median"
                    draw.text(
                        (1258, 16),
                        f"Mean D² {mean:.2f}   /   {category} sample D² {float(r['motion']):.2f}",
                        anchor="ra",
                        font=font,
                        fill="#8fdfdb",
                    )
                    draw.text(
                        (22, 440),
                        f"Open microwave   /   Scene {seed}   /   {t:.1f} s   /   Real time",
                        font=small,
                        fill="#ccdaee",
                    )
                    draw.text(
                        (1258, 440),
                        "DROID motion distance    ·    Lower is closer",
                        anchor="ra",
                        font=small,
                        fill="#ccdaee",
                    )
                    draw.rectangle((0, 422, 1280 * (frame + 1) / length, 425), fill="#67c2bd")
                    writer.write_frame(np.asarray(canvas))


if __name__ == "__main__":
    for kind in ("median", "best"):
        video(Path(f"work/style_{kind}.mp4"), best=kind == "best")
