"""Replay recorded trajectories with the corresponding lenses and renderers at 4x speed."""

import argparse
import json
from pathlib import Path

import imageio.v3 as iio
import mujoco as mj
import numpy as np
from _pick_place_scene import fetch_assets
from droid_filament import Filament
from droid_sim import RIGS
from PIL import Image, ImageDraw, ImageFont
from retention import Probe
from retention_rgb_report import phases


def replay(root, task, seed, out, conditions):
    assets = fetch_assets(Path("work/assets"))
    ep = Probe(task, seed, assets)
    engine = Filament(2)
    scene = engine.scene(ep.model)
    traces = []
    for name in conditions:
        (folder,) = [p for p in (root / name).glob(f"{task}-*") if (p / f"{seed}.npz").exists()]
        row = next(
            a for a in json.loads((folder / "results.json").read_text()) if a["seed"] == seed
        )
        row.update(phases(folder, row))
        with np.load(folder / f"{seed}.npz") as saved:
            traces.append((saved["qpos"], row))
    if len({(r["prompt"], r["rig"]) for _, r in traces}) != 1:
        raise ValueError("Mismatched cameras or prompts")
    with (
        mj.Renderer(ep.model, height=360, width=640) as classic,
        iio.imopen(out, "w", plugin="pyav") as writer,
    ):
        writer.init_video_stream("libx264", fps=25, pixel_format="yuv420p")
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
        small = ImageFont.truetype("DejaVuSans.ttf", 15)
        for frame in range(212):
            time = min(31.2, frame * 0.16)
            canvas = Image.new("RGB", (1152, 60 + 370 * len(traces)), "#0e1926")
            draw = ImageDraw.Draw(canvas)
            draw.text((16, 12), row["prompt"].capitalize(), font=font, fill="white")
            draw.text(
                (1136, 12),
                f"Seed {seed}   /   {row['rig'].title()} exterior   /   {time:4.1f} s   /   4×",
                anchor="ra",
                font=font,
                fill="#abcfe5",
            )
            for i, (q, r) in enumerate(traces):
                y = 50 + i * 370
                ep.data.qpos[:] = q[min(len(q) - 1, round(time / 0.02))]
                mj.mj_forward(ep.model, ep.data)
                rig = RIGS[r["rig"]]
                pair = (
                    engine.views(scene, ep.data, rig)
                    if r["renderer"] == "filament"
                    else rig.views(classic, ep.data)
                )
                canvas.paste(Image.fromarray(np.hstack(pair)).resize((1152, 324)), (0, y))
                label = r["renderer"].title()
                if r["checkpoint"] != "pi0_fast_droid":
                    label += "   /   " + r["checkpoint"]
                draw.text(
                    (16, y + 334), label + "    /    ZED 2 exterior", font=small, fill="#bddbed"
                )
                draw.text((592, y + 334), "ZED Mini wrist", font=small, fill="#bddbed")
                if time >= 29:
                    verdict = (
                        "Pass"
                        if r["success"]
                        else ("Placed, failed motion check" if r["reached"] else "No placement")
                    )
                    draw.text(
                        (1136, y + 334),
                        verdict,
                        font=small,
                        fill="#9befc3" if r["success"] else "#ffbcaf",
                        anchor="ra",
                    )
            if not frame:
                canvas.save(out.with_suffix(".png"))
            writer.write_frame(np.asarray(canvas))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("rgb"))
    p.add_argument("task", choices=("block", "bowl", "tabletop"))
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--conditions", nargs="+", default=["classic/untuned", "filament/untuned"])
    replay(**vars(p.parse_args()))
