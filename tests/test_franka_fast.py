from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/franka_fast"))
    import study

    return study


def test_experiment_grid(study):
    assert len(set(run.name for run in study.GRID)) == 72
    assert len([run for run in study.GRID if run.task == "all"]) == 12
    for run in study.GRID:
        paths = set(run.episodes())
        assert len(paths) == len(run.tasks) * run.budget
        assert not any("close" in task for task in run.tasks)
        larger = study.Run(100, run.task, run.method)
        assert paths <= set(larger.episodes())
        assert {p.parent.name for p in paths} == set(run.tasks)


def test_sample_clock(study):
    q = np.zeros((501, 15))
    q[:, 0] = np.arange(501) * 0.02 * 0.37
    q[:, 7] = q[:, 11] = 0.4
    u = np.zeros((500, 8))
    u[250:, 7] = 255
    ticks, states, actions = study.controls(q, u, 0.02)
    assert len(ticks) == 150 and set(np.diff(ticks)) == {3, 4}
    np.testing.assert_allclose(actions[:, 0], 0.37)
    np.testing.assert_allclose(states[:, 7], 0.5)
    np.testing.assert_array_equal(actions[:, 7], np.arange(150) >= 75)
    last = study.chunk(actions, 149)
    assert last.shape == (10, 8)
    np.testing.assert_array_equal(last, np.repeat(actions[-1:], 10, axis=0))
    with pytest.raises(ValueError):
        study.controls(q, u, 0.03)


def test_probe_pairing_and_missing_runs(study, tmp_path):
    import json

    import report

    path = tmp_path / "window.json"
    path.write_text(json.dumps([dict(episode=0, prompt="test", nll=[0.2] * 8)]))
    with pytest.raises(ValueError, match="Incomplete"):
        report.human_scores(path)
    with pytest.raises(ValueError, match="do not match"):
        report.paired({1: [1.0]}, {2: [1.0]})
    assert report.paired({1: [1.0, 2.0]}, {1: [1.5, 0.5]}) == (1, 1.5, 1.0, -0.5)
    with pytest.raises(ValueError, match="Missing evaluations"):
        report.report(tmp_path, False)


def test_read_droid_features_without_decoding_unused_images(study):
    import io
    import struct

    from droid import records, text

    # Minimal protobuf Example with two fields wrapped in a TFRecord.
    def field(value, kind=10):
        return bytes((kind, len(value))) + value

    key = "steps/language_instruction"
    entry = field(field(key.encode()) + field(field(field(b"open drawer")), 18))
    body = field(entry + field(field(b"unused") + field(b"pixels", 18)))
    record = struct.pack("<QI", len(body), 0) + body + bytes(4)
    stream = io.BytesIO(record * 2)
    prompts = [text(stream, r[key]) for r in records(stream)]
    assert prompts == ["open drawer"] * 2


def test_resample_bad_chunks_only(study):
    calls = []

    def predict(indices, attempt, temperature):
        calls.append((list(indices), temperature))
        return [(i, attempt) for i in indices]

    def decode(ids):
        i, attempt = ids
        if i == 3 and attempt < 2:
            raise ValueError("invalid DCT")
        if i == 6:
            return np.full((10, 8), np.nan)
        return np.full((10, 8), i + attempt)

    got = study.sample_chunks([1, 3, 6], predict, decode)
    assert calls == [([1, 3, 6], 0.0), ([3, 6], 0.4), ([3, 6], 0.4), ([6], 0.4)]
    assert got[1][1] == 0 and np.all(got[1][0] == 1)
    assert got[3][1] == 2 and np.all(got[3][0] == 5)
    assert got[6] == (None, 3)
    assert study.sample_chunks([], predict, decode) == {}


def test_human_prompt_filter(study):
    from droid import category

    assert category("open the top drawer") == "open_drawer"
    assert category("take the cup from the open drawer") is None
    assert category("open the cabinet above the microwave") is None
    assert category("open the microwave door") == "open_microwave"
    assert category("hang the cup on the wooden rack") == "mug"
    assert category("remove the cup from the dish rack") is None
    assert category("put the cube in a bowl") == "bowl"
    assert category("place the red block on the tray") == "block"


def test_controlled_initialization(study, tmp_path):
    assert study.initialization(tmp_path) == "pi0_fast_base"
    path = tmp_path / "initialization.txt"
    path.write_text("pi0_fast_droid\n")
    assert study.initialization(tmp_path) == "pi0_fast_droid"
    path.write_text("unknown")
    with pytest.raises(ValueError):
        study.initialization(tmp_path)


def test_paired_bootstrap(study):
    from paired import bootstrap

    a = {1: 0, 2: 2, 3: 1}
    b = {3: 2, 2: 0, 1: 1}
    # Opposite differences cancel for every episode before resampling.
    # The second task has one episode but receives equal task weight.
    groups = [[(a, b), (b, a)], [({1: 1}, {1: 0}), ({1: 1}, {1: 0})]]
    assert bootstrap(groups, draws=100) == (0.5, 0.5, 0.5)
    with pytest.raises(ValueError, match="Unmatched"):
        bootstrap([[(a, {1: 1})]])


def test_reference_trials_are_matched(study, tmp_path):
    import json

    from paired import outcomes

    rows = [dict(seed=study.EVAL_START + i, success=i < 2) for i in range(20)]
    trials = tmp_path / "block.json"
    trials.write_text(json.dumps(rows[::-1]))
    probe = dict(task="block", episode=0, shard=3, prompt="test", nll=[0.5] * 16)
    (tmp_path / "task-human.json").write_text(json.dumps([probe]))
    data = outcomes(tmp_path, "block")
    assert sum(data["success"].values()) == 2
    assert data["human_after"] == {(3, 0, "test"): 0.5}
    trials.write_text(json.dumps([rows[1], *rows[1:]]))
    with pytest.raises(ValueError, match="Unexpected evaluation seeds"):
        outcomes(tmp_path, "block")


def test_success_intervals_at_boundaries(study):
    from paired import wilson

    np.testing.assert_allclose(wilson(0, 20), (0, 0, 0.161125), atol=1e-6)
    np.testing.assert_allclose(wilson(20, 20), (1, 0.838875, 1), atol=1e-6)
    np.testing.assert_allclose(wilson(15, 20), (0.75, 0.531299, 0.888138), atol=1e-6)


def test_rerun_and_budget_contrasts(study, tmp_path, monkeypatch):
    import json

    import paired

    new, old = tmp_path / "new", tmp_path / "old"
    monkeypatch.setattr(paired, "METHODS", ("datafarm",))
    monkeypatch.setattr(paired, "SCOPES", ("single",))
    monkeypatch.setattr(paired, "PROMPTS", ("block",))
    monkeypatch.setattr(paired, "BUDGETS", (10, 100))
    for folder in (new, old):
        for budget in paired.BUDGETS:
            run = study.Run(budget, "block", "datafarm")
            train, evaluation = (folder / part / run.name for part in ("runs", "rollouts"))
            train.mkdir(parents=True)
            evaluation.mkdir(parents=True)
            manifest = dict(
                run=run.name, steps=3000, seed=42, batch=8, seeds={"block": list(range(budget))}
            )
            (train / "manifest.json").write_text(json.dumps(manifest))
            (evaluation / "complete").touch()
            win = folder == new and budget == 100
            trials = [dict(seed=study.EVAL_START + i, success=win) for i in range(20)]
            (evaluation / "block.json").write_text(json.dumps(trials))
            probe = dict(task="block", episode=0, prompt="test", nll=[1 if win else 2] * 16)
            (evaluation / "task-human.json").write_text(json.dumps([probe]))
    rows = list(paired.changes(new, old))
    assert rows[0][2:7] == ("datafarm", 100, "datafarm", 10, "success")
    assert rows[-1][2:7] == ("datafarm", 100, "datafarm_previous", 100, "human_after")
    assert [r[-3:] for r in rows] == [(v, v, v) for v in (1, -1, 0, 0, 1, -1)]
    with pytest.raises(ValueError, match="separate archive"):
        list(paired.changes(new, new))


def test_interval_sampling_units(study):
    from paired import mean_interval, shared_probe

    # Each task has equal weight even when episode counts differ.
    assert mean_interval([[0] * 17, [1] * 20], draws=100) == (0.5, 0.5, 0.5)
    # One shared probe of 31 episodes, with opposite deviations across policies.
    a = {i: [i] * 16 for i in range(31)}
    b = {i: [30 - i] * 16 for i in reversed(range(31))}
    assert mean_interval([shared_probe([a, b])], draws=100) == (15, 15, 15)
    with pytest.raises(ValueError, match="Mismatched"):
        shared_probe([a, {**b, 31: [0] * 16}])


def test_timing_conditions(study):
    assert len(study.TIMING_GRID) == 48
    for k in range(0, 48, 2):
        timed, upstream = study.TIMING_GRID[k : k + 2]
        assert timed.method == "datafarm" and upstream.method == "datafarm_tiptop"
        assert timed.tasks == upstream.tasks
        assert timed.budget == upstream.budget == study.BUDGETS[k // 12]
        assert (timed.task == "all") == (k % 12 == 10)


def test_timing_splits_reject_different_training_scenes(study, tmp_path):
    import json

    from paired import check_splits

    base, droid = tmp_path / "base", tmp_path / "droid"
    runs = study.TIMING_GRID[-2:]
    seeds = {t: list(range(100)) for t in study.PROMPTS}
    for folder in (base, droid):
        for run in runs:
            path = folder / "runs" / run.name
            path.mkdir(parents=True)
            manifest = dict(seeds=seeds, seed=42, batch=8, steps=15000)
            (path / "manifest.json").write_text(json.dumps(manifest))
    check_splits(base, droid, runs)
    seeds["mug"][-1] = 123
    for folder in (base, droid):
        (folder / "runs" / runs[1].name / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Unmatched timing"):
        check_splits(base, droid, runs)


def test_rerun_schedules_only_selected_method(study, tmp_path):
    import os
    import subprocess
    import sys

    base, droid = tmp_path / "base", tmp_path / "base-droid"
    examples = Path(__file__).resolve().parents[1] / "examples"
    for root in (base, droid):
        (root / "work").mkdir(parents=True)
        (root / "examples").symlink_to(examples, target_is_directory=True)
    (droid / "initialization.txt").write_text("pi0_fast_droid")
    (base / study.ROOT).mkdir()
    (droid / study.ROOT).symlink_to(base / study.ROOT, target_is_directory=True)
    log = tmp_path / "calls"
    stub = tmp_path / "sbatch"
    stub.write_text('#!/bin/bash\necho "$PWD $*" >> "$LOG"\nwc -l < "$LOG"\n')
    stub.chmod(0o755)
    env = os.environ | dict(
        PATH=f"{tmp_path}:{os.environ['PATH']}", LOG=str(log), PY=sys.executable
    )
    args = ["bash", "examples/franka_fast/rerun.sh", "datafarm", "25"]
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run(args, cwd=base, env=env, check=True, capture_output=True)
    assert not log.exists()
    for task in study.PROMPTS:
        directory = base / study.ROOT / "datafarm" / task
        directory.mkdir(parents=True)
        for i in range(10):
            (directory / f"{i:03}.npz").touch()
    subprocess.run(args, cwd=base, env=env, check=True, capture_output=True)
    jobs = log.read_text().splitlines()
    assert len(jobs) == 10
    assert all("--array=1,4,7,10,13" in job for job in jobs[:2])
    assert jobs[0].endswith("render.sh 10 20") and jobs[1].endswith("render.sh 20 25")
    for i, root in zip((2, 4, 6, 8), (base, droid, base, droid), strict=True):
        train, evaluate = jobs[i : i + 2]
        indices = "--array=34 " if i < 6 else "--array=19,22,25,28,31 "
        assert indices in train and indices in evaluate
        assert train.startswith(f"{root} ") and evaluate.startswith(f"{root} ")
        assert "--dependency=afterok:1:2 " in train
        assert f"--dependency=aftercorr:{i + 1} " in evaluate
