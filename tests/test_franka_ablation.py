from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def examples(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.syspath_prepend(str(root / "franka_fast"))


def test_single_removals_keep_rng_and_every_waypoint():
    from _ocbench import ABLATIONS, articulate, pose

    home = pose([0.4, 0, 0.25])

    def handle(u):
        return pose([np.cos(u), np.sin(u), 0.2], yaw=u)

    def make(omit):
        rng = np.random.default_rng(7)
        plan = articulate(rng, home, home, handle, hinge=True, omit=omit)
        return plan, rng.random()

    intact, draw = make(None)
    for name in ABLATIONS:
        plan, after = make(name)
        assert after == draw
        assert plan.names == intact.names
        assert np.all(np.diff(plan.times) > 0)
        if name in ("linear", "stops", "ease", "gate"):
            np.testing.assert_array_equal(plan.times, intact.times)
            for a, b in zip(plan.frames, intact.frames, strict=True):
                np.testing.assert_array_equal(a.target.xyz, b.target.xyz)
                np.testing.assert_array_equal(
                    a.target.rotation.as_quat(), b.target.rotation.as_quat()
                )
    assert not any(f.gate for f in make("gate")[0].frames)
    assert sum(f.gate for f in intact.frames) == 2
    with pytest.raises(ValueError):
        make("arc,gate")
    with pytest.raises(ValueError):
        articulate(np.random.default_rng(), home, home, handle, omit="gate")


def test_tracking_exception_requires_clean_opening():
    pytest.importorskip("mujoco")
    from retention_data import eligible

    row = dict(
        success=False, reason="joint tracking", reached=True, penetration_m=0, violation_rad=0
    )
    assert not eligible(row)
    assert eligible(row, True)
    for change in (
        dict(reached=False),
        dict(reason="collision"),
        dict(penetration_m=0.01),
        dict(violation_rad=0.003),
    ):
        assert not eligible(dict(row, **change), True)


def test_matching_requires_strict_control_and_all_variants():
    pytest.importorskip("mujoco")
    from ablation_data import VARIANTS, shared_seeds

    rows = [
        dict(
            variant=v,
            seed=s,
            physical=not (s == 0 and v == "arc"),
            passed_both=s != 1 and v == "intact",
        )
        for s in [3, 1, 0, 2]
        for v in VARIANTS
    ]
    assert shared_seeds(rows, 2) == [2, 3]
    with pytest.raises(ValueError):
        shared_seeds(rows, 3)
