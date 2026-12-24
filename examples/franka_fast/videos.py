"""Replay saved policy trials at a shared simulation clock, including failures."""

import argparse
import json
from pathlib import Path

import imageio.v3 as iio
import mujoco
import numpy as np
from _franka_tasks import Task
from _franka_video import COLORS, FPS, TITLES, camera, method_label
from _pick_place_scene import fetch_assets
from _pick_place_simulation import _font
from PIL import Image, ImageDraw
from study import (
    BUDGETS,
    EVAL_START,
    FAITHFUL_LABELS,
    METHODS,
    PROMPTS,
    TIMING_METHODS,
    Run,
    initialization,
)

WIDTH, HEIGHT = 512, 384
BG = "#101c28"


def record(root, run, task, seed):
    folder = root / "rollouts" / run.name
    results = json.loads((folder / f"{task}.json").read_text())
    row = next(r for r in results if r["seed"] == seed)
    row["method"] = run.method
    with np.load(folder / f"{task}-{seed}.npz") as f:
        row["states"] = f["qpos"]
        row["dt"] = float(f["dt"])
    if not np.isclose((len(row["states"]) - 1) * row["dt"], row["seconds"]):
        raise ValueError("Mismatched saved trajectory")
    row["wins"] = sum(r["success"] for r in results)
    row["trials"] = len(results)
    return row


def chapter(root, task, scope, budget, seed, speed, methods=METHODS, *, faithful=False):
    rows = [
        record(root, Run(budget, task if scope == "single" else "all", method), task, seed)
        for method in methods
    ]
    for row in rows:
        np.testing.assert_array_equal(row["states"][0], rows[0]["states"][0])
    scene = Task.sample(task, seed)
    model = scene.model(fetch_assets(Path("work/assets")))
    model.vis.quality.shadowsize = 1024
    model.vis.quality.offsamples = 2
    model.light_diffuse[:] *= 0.78
    data = mujoco.MjData(model)
    title, medium, small = _font(26), _font(21), _font(17)
    w = len(rows) * WIDTH
    length = max(row["seconds"] for row in rows)
    banner = "Single task" if scope == "single" else "Multitask"
    init = initialization(root).split("_")[-1].upper()
    details = (
        f"π₀-FAST {init}  /  {banner}  /  {budget} demos per task  /  Seed {seed}  /  {speed}×"
    )
    with mujoco.Renderer(model, HEIGHT, WIDTH) as renderer:
        for k in range(int(np.ceil(length * FPS / speed)) + FPS * 2):
            t = min(length, k * speed / FPS)
            canvas = Image.new("RGB", (w, HEIGHT + 144), BG)
            draw = ImageDraw.Draw(canvas)
            draw.text((20, 30), TITLES[task], font=title, anchor="lm", fill="white")
            draw.text((w - 20, 30), details, font=small, anchor="rm", fill="#d6e2ea")
            cam = camera(scene, t)
            for i, r in enumerate(rows):
                method = r["method"]
                x = i * WIDTH
                frame = min(round(t / r["dt"]), len(r["states"]) - 1)
                if k == 0 or t < length or r["last_frame"] != frame:
                    data.qpos[:] = r["states"][frame]
                    mujoco.mj_forward(model, data)
                    renderer.update_scene(data, camera=cam)
                    r["image"] = Image.fromarray(renderer.render())
                    r["last_frame"] = frame
                canvas.paste(r["image"], (x, 60))
                y = 60 + HEIGHT
                if i:
                    draw.line((x, 60, x, y), fill=BG, width=3)
                draw.text(
                    (x + 18, y + 28),
                    FAITHFUL_LABELS[method]
                    if faithful and method in FAITHFUL_LABELS
                    else method_label(method, methods),
                    font=medium,
                    anchor="lm",
                    fill=COLORS[method],
                )
                draw.text(
                    (x + WIDTH - 18, y + 28),
                    f"{r['wins']}/{r['trials']} passed",
                    font=small,
                    anchor="rm",
                    fill="#c4d4e0",
                )
                if t >= r["seconds"]:
                    text = "Success" if r["success"] else f"Failed · {r['reason']}"
                    color = "#a5efbf" if r["success"] else "#ffa89e"
                else:
                    text = f"{t:.1f} s"
                    color = "white"
                draw.text((x + 18, y + 58), text, font=small, anchor="lm", fill=color)
                retries = sum(e["resamples"] for e in r["decode_retries"] if e["step"] * 0.6 <= t)
                if retries:
                    draw.text(
                        (x + WIDTH - 18, y + 58),
                        f"Resamples {retries}",
                        font=small,
                        anchor="rm",
                        fill="#c4d4e0",
                    )
                draw.rectangle(
                    (x, y, x + round(WIDTH * t / max(length, 1e-3)), y + 3), fill=COLORS[method]
                )
            yield np.asarray(canvas)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("work/policies"))
    p.add_argument("--tasks", nargs="+", choices=PROMPTS, default=tuple(PROMPTS))
    p.add_argument("--seed", type=int, default=EVAL_START)
    p.add_argument("--budget", type=int, choices=BUDGETS, required=True)
    p.add_argument("--scope", choices=("single", "all"), required=True)
    p.add_argument("--speed", type=int, choices=(1, 2, 4), default=4)
    labels = p.add_mutually_exclusive_group()
    labels.add_argument("--timing-pairs", action="store_true")
    labels.add_argument(
        "--faithful", action="store_true", help="Label the DATAFARM rerun and archived TAMP control"
    )
    args = p.parse_args()
    methods = TIMING_METHODS if args.timing_pairs else METHODS
    folder = args.root / "videos"
    folder.mkdir(exist_ok=True, parents=True)
    prefix = f"{args.scope}-{args.budget}-{args.seed}-{args.speed}x"
    out = folder / f"{prefix}-{'-'.join(args.tasks)}.mp4"
    with iio.imopen(out, "w", plugin="pyav") as writer:
        writer.init_video_stream("libx264", fps=FPS, pixel_format="yuv420p")
        for name in args.tasks:
            for image in chapter(
                args.root,
                name,
                args.scope,
                args.budget,
                args.seed,
                args.speed,
                methods,
                faithful=args.faithful,
            ):
                writer.write_frame(image)
    print(out)
