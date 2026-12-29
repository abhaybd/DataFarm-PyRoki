from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
mj = pytest.importorskip("mujoco")


@pytest.fixture(autouse=True)
def examples(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    monkeypatch.syspath_prepend(str(ROOT / "examples/franka_fast"))


def test_droid_projection_and_resize():
    from droid_sim import HEIGHT, RIGS, WIDTH, pad

    eyes = [
        SimpleNamespace(pos=np.zeros(3), forward=np.zeros(3), up=np.zeros(3), frustum_near=0.02)
        for _ in range(2)
    ]
    renderer = SimpleNamespace(
        scene=SimpleNamespace(camera=eyes),
        width=WIDTH,
        height=HEIGHT,
        render=lambda: np.full((HEIGHT, WIDTH, 3), 127, dtype=np.uint8),
    )
    for rig in RIGS.values():
        for lens in (rig.zed2, rig.mini):
            im = pad(lens.render(renderer, np.zeros(3), np.eye(3)))
            assert im.shape == (224, 224, 3)
            assert (im[49:-49] == 127).all() and not im[:49].any() and not im[-49:].any()
            for eye in eyes:
                fx, fy, cx, cy = lens.k
                np.testing.assert_allclose(eye.pos, lens.xyz)
                assert eye.forward @ eye.up == pytest.approx(0)
                assert eye.frustum_top * fy / eye.frustum_near == pytest.approx(cy)
                assert eye.frustum_bottom * fy / eye.frustum_near == pytest.approx(cy - HEIGHT)
                assert WIDTH / 2 - eye.frustum_center * fx / eye.frustum_near == pytest.approx(cx)
        p, r = rig.zed2.pose(np.zeros(3), np.eye(3))
        assert r[:, 2] @ ([0.45, 0, 0.12] - p) > 0.5


def test_droid_action_units_and_clock():
    from droid_sim import track

    q = np.zeros(7)
    controls = []

    def step(ctrl):
        controls.append(ctrl)
        q[:] = ctrl[:7]

    ep = SimpleNamespace(
        data=SimpleNamespace(qpos=q),
        step=step,
        model=SimpleNamespace(jnt_range=np.tile([-2.0, 2.0], (7, 1))),
    )
    actions = np.zeros((15, 8))
    actions[:, 0] = 0.5
    actions[:8, -1] = 0.8
    track(ep, actions[:8], 0)
    track(ep, actions[8:], 8)
    assert len(controls) == 50
    assert controls[0][0] == pytest.approx(0.1)
    assert controls[-1][0] == pytest.approx(1.5)
    np.testing.assert_array_equal(np.array(controls)[:, 7], 255 * (np.arange(50) < 27))


def test_wrist_extrinsics_rigid_on_unrotated_flange():
    from _franka_tasks import Task
    from _pick_place_scene import MENAGERIE_COMMIT
    from droid_sim import RESET, RIGS

    assets = ROOT / "work/assets" / MENAGERIE_COMMIT
    if not (assets / "download_complete.json").is_file():
        pytest.skip("Run the Franka benchmark to cache the robot assets")
    task = Task.sample("block", 10000)
    model = task.model(assets, droid_mount=True)
    data = mj.MjData(model)
    lens = RIGS["right"].mini
    poses = []
    for q in (RESET, RESET + [0.3, 0.1, 0.1, 0.2, 0, 0, 0.6]):
        data.qpos[:7] = q
        mj.mj_forward(model, data)
        link = data.body("link7")
        flange = data.site("attachment_site")
        R = link.xmat.reshape(3, 3)
        np.testing.assert_allclose(flange.xmat, link.xmat, atol=1e-7)
        pos, rot = lens.pose(flange.xpos, flange.xmat.reshape(3, 3))
        poses.append(pos)
        np.testing.assert_allclose(
            R.T @ (pos - link.xpos), np.array(lens.xyz) + [0, 0, 0.107], atol=1e-7
        )
        np.testing.assert_allclose(data.site("rq_pinch").xmat, link.xmat, atol=1e-7)
        assert (data.site("rq_pinch").xpos - pos) @ rot[:, 2] > 0.12
    assert np.linalg.norm(poses[1] - poses[0]) > 0.08


def test_retention_requires_jointly_successful_prefix(tmp_path, monkeypatch):
    import json

    import retention_data as source

    monkeypatch.setattr(source, "REPLAY", tmp_path)
    for seed in range(4):
        for m in source.METHODS:
            if seed == 0 and m != "ocbench":
                continue
            folder = tmp_path / "open_microwave" / str(seed) / m
            folder.mkdir(parents=True)
            ok = seed != 0 and (seed != 2 or m != "tamp")
            (folder / "result.json").write_text(json.dumps(dict(success=ok)))
    assert source.matched("open_microwave", 2) == [1, 3]
    with pytest.raises(FileNotFoundError):
        source.matched("open_microwave", 3)


def test_retention_rejects_legacy_traces_and_keeps_own_cache(tmp_path):
    import json

    from franka_benchmark import read_result
    from study import DROID_ROOT, GRID

    path = tmp_path / "block" / "0" / "ocbench"
    path.mkdir(parents=True)
    f = path / "result.json"
    f.write_text(json.dumps({"protocol": "droid"}))
    with pytest.raises(ValueError, match="mount"):
        read_result(tmp_path, "block", 0, "ocbench")
    f.write_text("{}")
    with pytest.raises(ValueError, match="mount"):
        read_result(tmp_path, "block", 0, "ocbench", droid=True)
    assert not set(GRID[0].episodes()).intersection(GRID[0].episodes(DROID_ROOT))


def test_paired_success_includes_every_scene():
    from retention_report import summarize

    def outcomes(wins):
        return {
            i: dict(
                seed=i,
                task="open_drawer",
                rig="left" if i % 2 else "right",
                prompt="open",
                seconds_budget=30,
                reason=None,
                success=i in wins,
                reached=i in wins,
            )
            for i in range(4)
        }

    after = outcomes([0, 3])
    before = outcomes([0, 1])
    row = summarize(after, before)
    assert row["before_rate"] == row["success"] == 0.5
    assert row["change"] == 0
    assert summarize(after, outcomes([]))["change"] == 0.5
    after[3]["rig"] = "right"
    with pytest.raises(ValueError, match="Mismatched"):
        summarize(after, before)


def test_counterfactuals_keep_rig_geometry_and_scoring():
    from _pick_place_scene import MENAGERIE_COMMIT
    from retention import EVENTS, PROBES, Probe

    assets = ROOT / "work/assets" / MENAGERIE_COMMIT
    if not (assets / "download_complete.json").is_file():
        pytest.skip("Run the Franka benchmark to cache the robot assets")
    for control, target in EVENTS.items():
        a, b = Probe(control, 11000, assets), Probe(target, 11000, assets)
        assert PROBES[control] != PROBES[target] and a.name == b.name == target
        np.testing.assert_array_equal(a.data.qpos, b.data.qpos)
        np.testing.assert_array_equal(a.model.geom_size, b.model.geom_size)
        np.testing.assert_array_equal(a.model.body_mass, b.model.body_mass)


def test_two_color_reach_counterbalances_side_and_keeps_first_choice():
    from _pick_place_scene import MENAGERIE_COMMIT
    from retention import Probe

    assets = ROOT / "work/assets" / MENAGERIE_COMMIT
    if not (assets / "download_complete.json").is_file():
        pytest.skip("Run the Franka benchmark to cache the robot assets")
    for i in range(4):
        a, b = [Probe(k, 12000 + i, assets) for k in ("two_red", "two_blue")]
        np.testing.assert_array_equal(a.data.qpos, b.data.qpos)
        np.testing.assert_array_equal(a.model.geom_rgba, b.model.geom_rgba)
        assert a.colors["object"] == ("red" if i < 2 else "blue")
        # Move the bodies beneath the stationary pinch in turn.
        for obj in ("object", "second_block"):
            for _ in range(26):
                j = a.model.body(obj).jntadr[0]
                q = a.model.jnt_qposadr[j]
                a.data.qpos[q : q + 3] = a.data.site("rq_pinch").xpos - [0, 0, 0.06]
                a.data.qvel[:] = 0
                a.step(a.data.ctrl.copy())
            assert a.first == a.colors["object"]
            a.data.qpos[q : q + 3] = a.model.qpos0[q : q + 3]


def test_hybrid_feedback_converges_and_preserves_position_log():
    from _pick_place_scene import MENAGERIE_COMMIT
    from droid_impedance import Hybrid
    from droid_sim import RESET
    from retention import Probe

    assets = ROOT / "work/assets" / MENAGERIE_COMMIT
    if not (assets / "download_complete.json").is_file():
        pytest.skip("Run the Franka benchmark to cache the robot assets")
    ep = Probe("block", 10000, assets)
    ep.substep = Hybrid(ep.model)
    target = np.r_[RESET + [0.10, 0, 0, 0, 0, 0, 0.15], 0.0]
    start = ep.data.time
    for _ in range(75):
        ep.step(target)
    np.testing.assert_allclose(ep.data.qpos[:7], target[:7], atol=0.002)
    assert ep.data.time - start == pytest.approx(1.5)
    np.testing.assert_array_equal(ep.actions, np.tile(target, (75, 1)))
    assert np.max(np.abs(ep.data.ctrl[:7])) < 0.1


def test_tabletop_uses_real_bowl_and_scorer():
    from _pick_place_scene import MENAGERIE_COMMIT
    from droid_table import WOOD
    from retention import Probe

    cache = ROOT / "work/assets"
    if (
        not (cache / WOOD).exists()
        or not (cache / MENAGERIE_COMMIT / "download_complete.json").exists()
    ):
        pytest.skip("Table and arm asset cache needed")
    ep = Probe("tabletop", 10000, cache / MENAGERIE_COMMIT)
    assert ep.task.name == "bowl"
    m = ep.model
    assert (m.geom_type[m.geom_bodyid == m.body("bowl").id] == mj.mjtGeom.mjGEOM_MESH).all()
    assert not ep.task.outcome(m, ep.data)[0]
    ep.data.qpos[-7:-4] = np.r_[ep.task.goal[:2], 0.11]
    for _ in range(60):
        ep.step(ep.data.ctrl.copy())
    assert ep.task.outcome(m, ep.data)[0]


def test_rgb_phases_require_lift_and_release(tmp_path):
    from retention_rgb_report import phases

    q = np.zeros((12, 22))
    ctrl = np.zeros((11, 8))
    row = dict(task="bowl", seed=5, reason="joint tracking", reached=True)

    def score():
        np.savez(tmp_path / "5.npz", qpos=q, ctrl=ctrl, dt=0.02)
        return phases(tmp_path, row)

    assert not score()["pick_place"]
    q[1:6, 17] = 0.061
    ctrl[:4, 7] = 255
    assert not score()["lift"]
    ctrl[4, 7] = 255
    assert score()["pick_place"] and not score()["success"]
    row.update(
        reason="FAST retries exhausted", peak_tracking_rad=0.17, penetration_m=0, violation_rad=0
    )
    late = score()
    assert late["pick_place"] and late["decode_exhausted"] and late["decode_after_success"]
    assert late["reason"] == "joint tracking" and not late["success"]
    row["peak_tracking_rad"] = 0.15
    assert score()["success"]
    row["reached"] = False
    assert not score()["pick_place"] and score()["reason"] == "FAST retries exhausted"
    row["reached"] = True
    row["reason"] = None
    ctrl[-1, 7] = 255
    assert not score()["pick_place"]


def test_before_after_rates_when_solved_scenes_are_disjoint(tmp_path):
    import csv

    from retention_transfer import RUNS, paired_methods

    for task in ("bowl", "tabletop"):
        path = tmp_path / task / "filament"
        path.mkdir(parents=True)
        with (path / "trials.csv").open("w") as f:
            writer = csv.writer(f)
            writer.writerow(["run", "seed", "rig", "pick_place"])
            for i in range(60):
                for run, success in zip(
                    ["untuned", *RUNS], [i < 30, i < 30, i >= 30, False], strict=True
                ):
                    writer.writerow([run, i, ("right", "left")[i % 2], success])
    paired_methods(tmp_path)
    with (tmp_path / "methods.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 9
    pooled = {r["method"]: r for r in rows if r["task"] == "pooled"}
    swapped = pooled[RUNS[1]]
    assert int(swapped["trials"]) == 120
    assert float(swapped["before_rate"]) == float(swapped["after_rate"]) == 0.5
    assert float(swapped["difference"]) == 0
    assert float(swapped["lo95"]) < 0 < float(swapped["hi95"])
    assert float(pooled[RUNS[0]]["lo95"]) == float(pooled[RUNS[0]]["hi95"]) == 0
    assert float(pooled[RUNS[2]]["difference"]) == -0.5


def test_decode_after_earlier_placement_does_not_depend_on_final_gripper():
    from policy_score import query_ticks, score

    np.testing.assert_array_equal(query_ticks(80, 0.02, 8), [27, 53, 80])
    q = np.zeros((81, 22))
    ctrl = np.zeros((80, 8))
    row = dict(
        reached=False,
        reason="FAST retries exhausted",
        peak_tracking_rad=0.1,
        violation_rad=0,
        penetration_m=0,
    )
    q[2:8, 17] = 0.1
    ctrl[:8, 7] = 255
    q[27, 15] = 0.5
    ctrl[50:, 7] = 255
    result = score(row, "bowl", q, ctrl, goal_at=lambda pose: pose[15] == 0.5)
    assert result["pick_place"] and result["decode_after_success"] and result["success"]
    # Closing on the object, without ever releasing it, is not successful.
    ctrl[:, 7] = 255
    assert not score(row, "bowl", q, ctrl, goal_at=lambda pose: True)["pick_place"]
    # An early retry failure with no executed actions is an ordinary failure.
    early = score(row, "bowl", q[:1], ctrl[:0], goal_at=lambda pose: True)
    assert early["decode_exhausted"] and not early["decode_after_success"] and not early["success"]


def test_decode_after_opening_preserves_other_motion_checks():
    from policy_score import score

    row = dict(
        reached=True,
        reason="FAST retries exhausted",
        peak_tracking_rad=0.1,
        violation_rad=0,
        penetration_m=0,
    )
    assert score(row, "open_microwave")["success"]
    row["penetration_m"] = 0.004
    assert score(row, "open_microwave")["reason"] == "collision"
    row["reached"] = False
    assert score(row, "open_microwave")["reason"] == "FAST retries exhausted"


def test_long_run_reports_only_complete_tasks_and_paired_changes(tmp_path, monkeypatch):
    import json

    import retention_long_report as report
    from retention_long import checkpoint_name

    monkeypatch.setattr(report, "PILOT", ROOT / report.PILOT)

    def write(task, start, step, wins, suffix="long"):
        run = checkpoint_name(f"droid-ocbench-open_microwave-50-{suffix}", step)
        folder = tmp_path / "rgb/filament" / run / f"{task}-{start}"
        folder.mkdir(parents=True)
        rows = [
            dict(
                seed=start + i,
                task=task,
                rig="left" if i % 2 else "right",
                checkpoint=run,
                renderer="filament",
                resolution=[1280, 720],
                chunk=8,
                hybrid=False,
                seconds_budget=30,
                success=False,
                pick_place=i < wins,
                decode_after_success=i == 0,
                decode_exhausted=i == 0,
            )
            for i in range(20)
        ]
        path = folder / "results.json"
        path.write_text(json.dumps(rows))
        return path

    for start in (13000, 13020, 13040):
        write("bowl", start, 250, 8, "early")
        write("bowl", start, 1500, 12)
    early, _ = report.collect(tmp_path, early=True)
    brick = [r for r in early if r["task"] == "bowl"]
    assert [r["step"] for r in brick] == [0, 250, 1500]
    assert brick[1]["wins"] == 24
    assert brick[1]["delta_vs_1500"] == pytest.approx(-0.2)
    assert brick[1]["delta_vs_untuned"] == pytest.approx(-8 / 60)
    assert not any(r["step"] and r["task"] == "pooled" for r in early)

    write("bowl", 13000, 3000, 10)
    partial, _ = report.collect(tmp_path)
    assert {r["step"] for r in partial} == {0, 1500}
    for step in (3000, 6000):
        for start in (13000, 13020, 13040, 14000, 14020, 14040):
            if start == 13000 and step == 3000:
                continue
            last = write(
                "bowl" if start < 14000 else "tabletop", start, step, 10 if step == 3000 else 15
            )
    summary, trials = report.collect(tmp_path)
    pooled = [r for r in summary if r["task"] == "pooled"]
    assert [(r["step"], r["wins"], r["n"]) for r in pooled] == [
        (0, 80, 120),
        (3000, 60, 120),
        (6000, 90, 120),
    ]
    assert pooled[-1]["delta_vs_3000"] == pytest.approx(0.25)
    assert pooled[-1]["delta_vs_untuned"] == pytest.approx(10 / 120)
    assert pooled[-1]["after_success"] == 6
    assert len(trials) == 140 + 60 + 2 * 120
    last.write_text("[]")
    with pytest.raises(ValueError, match="Unexpected evaluation seeds"):
        report.collect(tmp_path)


def test_expanded_baseline_combines_pilot_and_fresh_scenes(tmp_path, monkeypatch):
    import json

    import retention_long_report as report

    monkeypatch.setattr(report, "PILOT", ROOT / report.PILOT)
    with pytest.raises(ValueError, match="Missing untuned"):
        report.collect(tmp_path, expanded=True)

    for task, (start, original) in report.TASKS.items():
        source = task == "open_microwave"
        root = tmp_path / ("retention" if source else "rgb/filament") / "untuned"
        for first in range(start + original, start + 100, 20):
            folder = root / f"{task}-{first}"
            folder.mkdir(parents=True)
            rows = [
                dict(
                    seed=seed,
                    task=task,
                    rig="left" if seed % 2 else "right",
                    checkpoint="pi0_fast_droid",
                    renderer="classic" if source else "filament",
                    resolution=[320, 180] if source else [1280, 720],
                    chunk=8,
                    hybrid=False,
                    seconds_budget=30,
                    success=False,
                    reached=True,
                    pick_place=seed % 2 == 0,
                    decode_after_success=False,
                    decode_exhausted=False,
                )
                for seed in range(first, first + 20)
            ]
            path = folder / "results.json"
            path.write_text(json.dumps(rows))

    summary, trials = report.collect(tmp_path, early=True, expanded=True)
    assert [(r["task"], r["wins"], r["n"]) for r in summary] == [
        ("open_microwave", 82, 100),
        ("bowl", 52, 100),
        ("tabletop", 68, 100),
        ("pooled", 120, 200),
    ]
    assert len({r["seed"] for r in trials}) == len(trials) == 300
    assert len(report.collect(tmp_path)[1]) == 140
    rows[0]["checkpoint"] = "wrong-policy"
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="Mismatched evaluation"):
        report.collect(tmp_path, expanded=True)
