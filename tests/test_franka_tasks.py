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
    from _franka_assets import VERSION
    from _pick_place_scene import MENAGERIE_COMMIT

    path = ROOT / "work/assets" / MENAGERIE_COMMIT
    if not (path / "download_complete.json").is_file():
        pytest.skip("Run the Franka benchmark to cache the robot assets")
    if not (path.parent / f"objects-{VERSION}").is_dir():
        pytest.skip("Prefetch the object packs to test the asset-backed scenes")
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
            offset = np.array([0, -0.006, 0])
            if task.hinge:
                offset = data.body("object").xmat.reshape(3, 3) @ [0, -0.003, 0.045]
            np.testing.assert_allclose(
                data.geom("handle").xpos + offset, task.handle(fraction).xyz, atol=1e-8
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


def test_object_visuals_and_abc_collisions_are_meshes(assets):
    from _franka_tasks import Task

    for name, models in [
        ("mug", ["object", "tree"]),
        ("bowl", ["bowl"]),
        ("open_drawer", ["base", "object"]),
        ("open_microwave", ["oven", "object"]),
    ]:
        model = Task.sample(name, 0).model(assets)
        for body in models:
            geoms = model.geom_bodyid == model.body(body).id
            visible = geoms & (model.geom_contype == 0) & (model.geom_conaffinity == 0)
            assert np.any(visible)
            assert np.all(model.geom_type[visible] == mujoco.mjtGeom.mjGEOM_MESH)
            if name in {"mug", "bowl"}:
                assert np.count_nonzero(geoms & ~visible) > 5
                assert np.all(model.geom_type[geoms] == mujoco.mjtGeom.mjGEOM_MESH)


def test_brick_falls_below_bowl_rim_and_must_contact_bowl(assets):
    from _franka_tasks import Task
    from _pick_place_scene import initial_state

    task = Task.sample("bowl", 913)
    model = task.model(assets)
    data = initial_state(model)
    data.qpos[-7:-4] = task.goal
    mujoco.mj_forward(model, data)
    assert not task.outcome(model, data)[0]
    mujoco.mj_step(model, data, 500)
    assert task.outcome(model, data)[0]
    assert data.body("object").xpos[2] < 0.075


def test_failed_object_download_never_publishes_a_partial_cache(tmp_path, monkeypatch):
    import _franka_assets as sources

    monkeypatch.setattr(sources, "download", lambda url: b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        sources.objects(tmp_path)
    assert not list(tmp_path.iterdir())
