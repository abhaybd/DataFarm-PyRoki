"""Matched OCBench candidates at the DROID control rate, with noisy execution tests."""

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
from study import HZ

TASKS = ("block", "open_microwave")
COUNT = 20
TRIALS = 8
SIGMA = 0.035
ROOT = Path("work/candidates")
VARIANTS = ("random", "low", "median", "high", "motion", "robust")


def noise(seed, trial, n):
    """Common perturbation sequence within each scene. Keep gripper labels unchanged."""
    rng = np.random.default_rng([146, seed, trial])
    return rng.normal(0, SIGMA, (n, 7))


def make_episode(scene, model, rng=None, commands=None, perturbation=None):
    from _franka_rollout import DT, Episode, RejectedRollout
    from droid_sim import RESET, track
    from policy_score import score
    from retention_data import eligible

    ep = Episode(scene, model, home=RESET)
    actions = []
    try:
        if rng is not None:
            ep.ocbench(rng)
        elif perturbation is None:
            ticks = np.rint(np.arange(int(len(commands) * DT * HZ) + 1) / (DT * HZ)).astype(int)
            for i, (a, b) in enumerate(zip(ticks[:-1], ticks[1:], strict=True)):
                command = commands[a:b].mean(axis=0)
                arm = np.clip((command[:7] - ep.data.qpos[:7]) / 0.2, -1, 1)
                action = np.r_[arm, float(command[7] > 127.5)].astype("f")
                actions.append(action)
                track(ep, action[None], i)
        else:
            noisy = commands.copy()
            noisy[:, :7] += perturbation
            track(ep, noisy, 0)
        outcome = ep.finish(io.BytesIO())
    except RejectedRollout:
        return None
    if not eligible(outcome, True):
        return None
    if (
        scene.name == "block"
        and not score(outcome, scene.name, np.asarray(ep.states), np.asarray(ep.actions))[
            "pick_place"
        ]
    ):
        return None
    return ep, outcome, np.asarray(actions)


def generate(task, index, seed, limit=90):
    from _franka_rollout import DT
    from _franka_tasks import Task
    from _pick_place_scene import fetch_assets

    start = time.monotonic()
    scene = Task.sample(task, seed)
    model = scene.model(fetch_assets(Path("work/assets")), droid_mount=True)
    folder = ROOT / task / str(index)
    folder.mkdir(exist_ok=True, parents=True)
    records = []
    for attempt in range(limit):
        dst = folder / f"{len(records):02}.npz"
        if dst.exists():
            with np.load(dst) as f:
                rec = json.loads(str(f["record"]))
            if rec["seed"] != seed or rec["attempt"] != attempt:
                if rec["seed"] != seed or rec["attempt"] < attempt:
                    raise ValueError("Stale candidate")
                continue
        else:
            rng = np.random.default_rng([seed, TASKS.index(task), 314, attempt])
            raw = make_episode(scene, model, rng=rng)
            if raw is None:
                continue
            replay = make_episode(scene, model, commands=np.asarray(raw[0].actions))
            if replay is None:
                continue
            ep, outcome, actions = replay
            ticks = np.rint(np.arange(len(actions)) / (HZ * DT)).astype(int)
            rec = dict(
                task=task,
                index=index,
                seed=seed,
                candidate=len(records),
                attempt=attempt,
                steps=len(actions),
                strict=raw[1]["success"] and outcome["success"],
                retries=len(raw[1]["retry_steps"]),
            )
            tmp = dst.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                qpos=np.asarray(ep.states),
                dt=DT,
                actions=actions,
                ticks=ticks,
                record=json.dumps(rec),
            )
            tmp.replace(dst)
            print("Candidate", rec, round(time.monotonic() - start, 1), flush=True)
        records.append(rec)
        if len(records) == COUNT:
            break
    if len(records) != COUNT:
        raise ValueError(f"Only {len(records)} successes on {task} {seed}")
    (folder / "manifest.json").write_text(json.dumps(records))
    print("Generated", task, index, round(time.monotonic() - start, 1))


def robust(task, index):
    from _franka_tasks import Task
    from _pick_place_scene import fetch_assets

    folder = ROOT / task / str(index)
    records = json.loads((folder / "manifest.json").read_text())
    seed = records[0]["seed"]
    scene = Task.sample(task, seed)
    model = scene.model(fetch_assets(Path("work/assets")), droid_mount=True)
    results = []
    for rec in records:
        with np.load(folder / f"{rec['candidate']:02}.npz") as f:
            actions = f["actions"]
        wins = [
            int(
                make_episode(
                    scene, model, commands=actions, perturbation=noise(seed, i, len(actions))
                )
                is not None
            )
            for i in range(TRIALS)
        ]
        results.append(wins)
        print("Robust", index, rec["candidate"], sum(wins))
    (folder / "robust.json").write_text(json.dumps(dict(sigma=SIGMA, outcomes=results)))


def render(task, index):
    import mujoco as mj
    from _franka_tasks import Task
    from _pick_place_scene import fetch_assets
    from droid_sim import HEIGHT, RIGS, WIDTH, pad
    from PIL import Image
    from study import OBS_STRIDE, state

    folder = ROOT / task / str(index)
    records = json.loads((folder / "manifest.json").read_text())
    seed = records[0]["seed"]
    rig = "right" if index % 2 == 0 else "left"
    model = Task.sample(task, seed).model(fetch_assets(Path("work/assets")), droid_mount=True)
    model.vis.quality.offsamples = 0
    data = mj.MjData(model)
    with mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        for r in records:
            path = folder / f"{r['candidate']:02}.npz"
            dst = folder / f"rgb-{path.name}"
            if dst.exists():
                continue
            with np.load(path) as f:
                q = f["qpos"][f["ticks"]]
                actions = f["actions"]
            buf = io.BytesIO()
            ends = [0]
            for pose in q[::OBS_STRIDE]:
                data.qpos[:] = pose
                mj.mj_forward(model, data)
                views = RIGS[rig].views(renderer, data)
                rgb = np.hstack([pad(view) for view in views])
                Image.fromarray(rgb).save(buf, format="JPEG", quality=95)
                ends.append(buf.tell())
            tmp = dst.with_suffix(".tmp.npz")
            np.savez(
                tmp,
                seed=seed,
                rig=rig,
                states=state(q).astype("f"),
                actions=actions,
                ends=ends,
                frames=np.frombuffer(buf.getbuffer(), np.uint8),
            )
            tmp.replace(dst)
            print("Rendered", dst, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["generate", "robust", "render"])
    p.add_argument("index", type=int)
    p.add_argument("--limit", type=int, default=90)
    args = p.parse_args()
    task = TASKS[args.index // 50]
    index = args.index % 50
    if args.mode == "generate":
        generate(task, index, index, args.limit)
    elif args.mode == "robust":
        robust(task, index)
    else:
        render(task, index)
