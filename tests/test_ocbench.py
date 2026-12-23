import numpy as np
import pytest


@pytest.fixture
def oc(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import _ocbench

    return _ocbench


def test_pick_schedule(oc):
    home = oc.pose([0.4, 0, 0.45])
    start = oc.pose([0.46, -0.2, 0.026])
    goal = oc.pose([0.54, 0.2, 0.04])

    def make():
        return oc.pick_place(np.random.default_rng(17), home, home, start, goal, order=2)

    plan = make()
    xyz, rot, grip = plan.sample(plan.times)
    np.testing.assert_allclose(xyz, [f.target.xyz for f in plan.frames], atol=1e-10)
    np.testing.assert_allclose(grip, [f.grip for f in plan.frames], atol=1e-10)
    assert np.all(
        np.diff(plan.times) >= 1.875 * np.linalg.norm(np.diff(xyz, axis=0), axis=1) / 0.3 - 1e-9
    )
    assert [f.name for f in plan.frames if f.gate] == ["pick", "place"]
    for name in ("initial", "place_start", "place_end", "final"):
        t = plan.times[plan.names.index(name)]
        np.testing.assert_allclose(plan.spline(t, 1), 0, atol=1e-12)
    t = np.linspace(0, plan.times[-1], 400)
    np.testing.assert_array_equal(plan.sample(t)[0], make().sample(t)[0])
    assert abs(plan.frames[1].target.yaw - start.yaw) <= 0.04
    assert grip[plan.names.index("postpick")] == 1
    assert grip[plan.names.index("place_end")] == 0
    assert np.allclose(rot[0].as_matrix(), home.rotation.as_matrix())


def test_drawer_uses_handle_and_smooth_grip(oc):
    home = oc.pose([0.4, 0, 0.45])

    def handle(u):
        return oc.pose([0.53 - u * 0.15, 0, 0.10])

    plan = oc.articulate(np.random.default_rng(2), home, home, handle)
    i = plan.names.index("grasp_start")
    xyz, _, grip = plan.sample([plan.times[i] + (plan.times[i + 1] - plan.times[i]) / 4])
    np.testing.assert_allclose(xyz[0], handle(0).xyz)
    assert grip[0] == pytest.approx(6 * 0.25**5 - 15 * 0.25**4 + 10 * 0.25**3)
    np.testing.assert_allclose(plan.frames[plan.names.index("move")].target.xyz, handle(1).xyz)
