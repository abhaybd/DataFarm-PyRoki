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


@pytest.mark.parametrize(
    "step,seed,index,variant,task,start",
    [
        (3000, 42, 0, "intact", "", 10000),
        (3000, 43, 284, "return", "filament tabletop", 14080),
        (3000, 42, 20, "flip", "filament bowl", 13000),
        (750, 43, 94, "return", "", 10080),
    ],
)
def test_eval_job_layout(tmp_path, step, seed, index, variant, task, start):
    import os
    import subprocess

    from _ocbench import ABLATIONS

    source = Path(__file__).resolve().parents[1] / "examples/franka_fast/retention_regularized.sh"
    staged = tmp_path / "examples/franka_fast"
    staged.mkdir(parents=True)
    for script in ["retention.sh", "retention_rgb.sh"]:
        (staged / script).write_text('echo "$@"\n')
    folder = tmp_path / "work/droid-replay"
    folder.mkdir(parents=True)
    (folder / "variants.txt").write_text("\n".join(("intact", *ABLATIONS)) + "\n")
    suffix = "-s43" if seed == 43 else ""
    run = f"droid-{variant}-open_microwave-50{suffix}-lora64-step{step}"
    (tmp_path / "runs" / run).mkdir(parents=True)
    (tmp_path / "runs" / run / "complete").touch()
    cmd = ["bash", source, "ablation", str(step), str(seed)]
    output = subprocess.check_output(
        cmd, cwd=tmp_path, text=True, env=dict(os.environ, SLURM_ARRAY_TASK_ID=str(index))
    )
    assert output.strip() == f"{task} --start {start} --run {run}".strip()


def test_pair_training_seeds_before_scene_resampling():
    from ablation_report import compare, correct, swap_pvalue

    control = {("bowl", "left", i): {42: 1, 43: 0} for i in range(5)}
    removed = {k: {42: 0, 43: 1} for k in control}
    result = compare(control, removed)
    assert result["seed42"] == 1 and result["seed43"] == -1
    assert result["lo95"] == result["hi95"] == result["contribution"] == 0
    assert result["p"] == 1
    assert swap_pvalue(np.array([2, 1, 2, 0])) == 0.25
    assert swap_pvalue(np.array([2, -1, 2, 0])) == 0.5
    with pytest.raises(ValueError):
        compare(control, {})
    removed[("bowl", "left", 0)].pop(43)
    with pytest.raises(ValueError):
        compare(control, removed)
    tests = [dict(step=3000, task="pooled", p=p) for p in (0.01, 0.012, 0.1)]
    correct(tests)
    assert [r["holm"] for r in tests] == [0.03, 0.03, 0.1]
