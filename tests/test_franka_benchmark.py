from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")


@pytest.fixture(autouse=True)
def examples(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))


def test_pooled_counts_keep_rejections_and_retries():
    from franka_benchmark import summarize

    rows = [
        dict(task="block", method="ocbench", success=True, reached=True, retry_steps=[1, 2]),
        dict(task="block", method="ocbench", success=True, reached=True, retry_steps=[]),
        dict(
            task="mug",
            method="ocbench",
            success=False,
            reached=False,
            retry_steps=[3],
            supported=True,
            threaded=True,
        ),
    ]
    result = summarize(rows)
    assert result["block"]["ocbench"]["rate"] == 1
    assert result["pooled"]["ocbench"] == dict(
        successes=2,
        trials=3,
        rate=2 / 3,
        reached=2,
        object_goal=3,
        retried=2,
        retries=3,
        recovered=1,
    )


def test_feedback_retries_and_records_failed_attempts(monkeypatch, tmp_path):
    from _franka_rollout import Episode
    from _franka_tasks import Task
    from _pick_place_scene import MENAGERIE_COMMIT

    assets = Path(__file__).resolve().parents[1] / "work/assets" / MENAGERIE_COMMIT
    if not (assets / "download_complete.json").is_file():
        pytest.skip("Run the Franka benchmark to cache the robot assets")
    task = Task.sample("block", 0)
    episode = Episode(task, task.model(assets))
    step = episode.step

    def hold_open(action):
        action[-1] = 0
        step(action)

    monkeypatch.setattr(episode, "step", hold_open)
    episode.ocbench(np.random.default_rng(0))
    result = episode.finish(tmp_path / "trajectory.npz")
    assert not result["success"]
    first, second = result["retry_steps"]
    with np.load(tmp_path / "trajectory.npz") as record:
        assert 0 < first < second < len(record["ctrl"])
        assert len(record["qpos"]) == len(record["ctrl"]) + 1


def test_manifest_excludes_rejections_and_report_excludes_extra_seeds(tmp_path):
    import csv
    import json
    from argparse import Namespace

    from _franka_tasks import Task
    from franka_benchmark import VERSION, demos, report

    args = Namespace(
        tasks=["block"], methods=["ocbench"], start=0, trials=2, max_attempts=3, output=tmp_path
    )
    for seed in range(3):
        task = Task.sample("block", seed)
        path = tmp_path / "block" / str(seed) / "ocbench"
        path.mkdir(parents=True)
        row = dict(
            assets=VERSION,
            task=task.name,
            seed=seed,
            method="ocbench",
            success=seed != 0,
            retry_steps=[],
            reached=seed != 0,
            start=task.start.tolist(),
            goal=task.goal.tolist(),
            yaw=task.yaw,
        )
        (path / "result.json").write_text(json.dumps(row))
        (path / "trajectory.npz").touch()
    demos(args)
    report(args)
    with (tmp_path / "demos.csv").open() as f:
        assert [r["seed"] for r in csv.DictReader(f)] == ["1", "2"]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["pooled"]["ocbench"]["rate"] == 0.5
    del row["assets"]
    (path / "result.json").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Mismatched"):
        demos(args)


def test_cannot_reuse_modified_datafarm_trials(tmp_path):
    import json

    from franka_benchmark import read_result

    path = tmp_path / "block/0/datafarm"
    path.mkdir(parents=True)
    (path / "result.json").write_text(json.dumps({"success": True}))
    with pytest.raises(ValueError, match="Different DATAFARM retimer"):
        read_result(tmp_path, "block", 0, "datafarm")


@pytest.mark.parametrize("method", ["datafarm", "tamp"])
def test_planning_grid_checked_on_reuse(tmp_path, method):
    import json

    from _franka_planning_config import baseline_clock, leg_grid
    from _franka_tasks import Task
    from franka_benchmark import RETIMER, VERSION, read_result

    task = Task.sample("block", 0)
    folder = tmp_path / "block" / "0" / method
    folder.mkdir(parents=True)
    result = folder / "result.json"
    scene = dict(
        assets=VERSION,
        task=task.name,
        seed=0,
        method=method,
        start=task.start.tolist(),
        goal=task.goal.tolist(),
        yaw=task.yaw,
    )
    if method == "datafarm":
        scene["retimer"] = RETIMER
    else:
        for old in ({}, {"baseline_clock": baseline_clock() | {"velocity_cap_rad_s": 1.0}}):
            result.write_text(json.dumps(scene | leg_grid() | old))
            with pytest.raises(ValueError, match="Different TAMP timing"):
                read_result(tmp_path, "block", 0, method)
        scene["baseline_clock"] = baseline_clock()
    assert leg_grid() == {"waypoints_per_leg": 32, "source_dt": 0.15}
    result.write_text(json.dumps(scene | leg_grid()))
    assert read_result(tmp_path, "block", 0, method)["source_dt"] == 0.15
    for grid in ({}, leg_grid() | {"source_dt": 0.1}, leg_grid() | {"waypoints_per_leg": 20}):
        result.write_text(json.dumps(scene | grid))
        with pytest.raises(ValueError, match="Different planning grid"):
            read_result(tmp_path, "block", 0, method)
