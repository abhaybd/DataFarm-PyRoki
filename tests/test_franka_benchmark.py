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


def test_timing_pair_solves_path_once(monkeypatch):
    pytest.importorskip("pyroki")
    from _franka_planning import TaskPlanner

    planner = object.__new__(TaskPlanner)
    calls = []
    monkeypatch.setattr(planner, "_plan", lambda *args: calls.append(args) or object())
    monkeypatch.setattr(planner, "_commands", lambda steps, retime: (steps, retime))
    shared = {}
    a, flag_a = planner.plan("task", None, None, tiptop=False, shared=shared)
    b, flag_b = planner.plan("task", None, None, tiptop=True, shared=shared)
    assert len(calls) == 1 and a is b and not flag_a and flag_b
    c, _ = planner.plan("another task", None, None)
    assert len(calls) == 2 and c is not a


def test_timing_demos_require_both_successes(monkeypatch, tmp_path):
    import csv
    from argparse import Namespace

    import franka_benchmark as fb

    for seed in range(3):
        folder = tmp_path / "block" / str(seed)
        for method in ("datafarm", fb.TIPTOP):
            (folder / method).mkdir(parents=True)
            (folder / method / "result.json").touch()
            (folder / method / "trajectory.npz").touch()
    monkeypatch.setattr(
        fb,
        "read_result",
        lambda root, task, seed, method: {
            "success": seed == 2 or (seed == 0) == (method == fb.TIPTOP)
        },
    )
    args = Namespace(
        output=tmp_path,
        tasks=["block"],
        methods=["datafarm", fb.TIPTOP],
        trials=1,
        start=0,
        max_attempts=3,
    )
    with pytest.raises(ValueError, match="shared path"):
        fb.demos(args)
    (tmp_path / "block" / "2" / "geometry.npz").touch()
    fb.demos(args)
    with (tmp_path / "demos.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["seed"] for r in rows] == ["2", "2"]
    assert {r["method"] for r in rows} == set(args.methods)


def test_tiptop_retimes_each_stroke_and_keeps_dwells(monkeypatch):
    from types import SimpleNamespace

    import _franka_tiptop as adapter

    from datafarm_pyroki import GripperEvent, MotionLeg, RetimingError

    calls = []

    def fit(q, dt, duration, vel, acc, **options):
        calls.append((duration, options))
        return q.copy(), None, None, dt * 1.5

    engine = SimpleNamespace(encoder_retime_group=fit)
    monkeypatch.setattr(adapter, "upstream", lambda: engine)
    path = np.linspace(np.zeros(7), np.ones(7), 21)
    steps = [
        MotionLeg(path, 0.1),
        GripperEvent("close", dwell_seconds=0.7),
        MotionLeg(path[::-1], 0.1),
        GripperEvent("open", dwell_seconds=0.55),
        MotionLeg(path, 0.1),
    ]
    positions, times, events, records, _ = adapter.timeline(steps)
    assert [(r["lead_speed"], r["trail_speed"]) for r in records] == [
        (0, 0.07),
        (0.07, 0.07),
        (0.07, 0),
    ]
    assert all(np.isclose(d, 2) and o["smoothing"] == 3e-4 for d, o in calls)
    assert [e["command"] for e in events] == ["close", "open"]
    np.testing.assert_allclose([e["time"] for e in events], [3, 6.7])
    assert len(positions) == len(times) and np.all(np.diff(times) > 0)
    assert np.isclose(times[-1], 10.25)

    def no_solution(*args, **kwargs):
        raise RuntimeError("Encoder re-timing found no duration in bounds")

    engine.encoder_retime_group = no_solution
    with pytest.raises(RetimingError):
        adapter.timeline(steps)
