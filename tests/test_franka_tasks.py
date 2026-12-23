from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def examples(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))


@pytest.fixture
def assets():
    from _pick_place_scene import MENAGERIE_COMMIT

    path = ROOT / "work/assets" / MENAGERIE_COMMIT
    if not (path / "download_complete.json").is_file():
        pytest.skip("Run the Franka benchmark to cache the robot assets")
    return path


def test_task_geometry_and_randomization():
    from _franka_tasks import TASKS, Task

    for name in TASKS:
        task = Task.sample(name, 0)
        np.testing.assert_array_equal(task.start, Task.sample(name, 0).start)
        assert not np.array_equal(task.start, Task.sample(name, 1).start)
        if task.articulated:
            assert task.joint(0) != task.joint(1)
            assert task.joint(0) == (0 if name.startswith("open") else task.travel)


def test_handle_matches_mujoco(assets):
    from _franka_tasks import TASKS, Task

    for name in TASKS:
        task = Task.sample(name, 1)
        if not task.articulated:
            continue
        model = task.model(assets)
        data = mujoco.MjData(model)
        for fraction in (0, 0.25, 0.5, 1):
            data.joint("travel").qpos[0] = task.joint(fraction)
            mujoco.mj_forward(model, data)
            np.testing.assert_allclose(
                data.geom("handle").xpos, task.handle(fraction).xyz, atol=1e-8
            )
            assert task.outcome(model, data)[0] == (fraction == 1)


def test_mug_needs_peg_support_and_threading(assets):
    from _franka_tasks import Task

    task = Task.sample("mug", 2)
    model = task.model(assets)
    data = mujoco.MjData(model)
    assert not np.any(model.eq_type == mujoco.mjtEq.mjEQ_WELD)
    for x, z, expected in [(0, 0, False), (0, -0.0201, True), (-0.15, -0.0201, False)]:
        data.qpos[-7:-4] = task.goal + [x, 0, z]
        mujoco.mj_forward(model, data)
        assert task.outcome(model, data)[0] == expected
