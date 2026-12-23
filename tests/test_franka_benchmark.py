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
        dict(task="block", method="ocbench", success=True, retry_steps=[1, 2]),
        dict(task="block", method="ocbench", success=True, retry_steps=[]),
        dict(task="mug", method="ocbench", success=False, retry_steps=[3]),
    ]
    result = summarize(rows)
    assert result["block"]["ocbench"]["rate"] == 1
    assert result["pooled"]["ocbench"] == dict(
        successes=2, trials=3, rate=2 / 3, retried=2, retries=3, recovered=1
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
