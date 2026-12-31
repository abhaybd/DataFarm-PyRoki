import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def examples(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    monkeypatch.syspath_prepend(str(ROOT / "examples/franka_fast"))


def test_original_shared_selection(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    import original_data as data

    methods = ("datafarm", "original")

    def record(root, task, seed, mode):
        return dict(accepted=(seed, mode) not in {(0, "datafarm"), (1, "original")}, index=None)

    monkeypatch.setattr(data, "record", record)
    for seed in range(2, 52):
        for method in methods:
            source = tmp_path / "port" if method == "datafarm" else tmp_path
            folder = source / "droid-replay/block" / str(seed) / method
            folder.mkdir(parents=True)
            for file in ("targets.npz", "trajectory.npz"):
                (folder / file).write_text(f"{method}-{seed}")
    with pytest.raises(ValueError):
        data.select(tmp_path, "block", range(51), methods)
    data.select(tmp_path, "block", range(52), methods)
    path = tmp_path / "selected/block"
    assert json.loads((path / "seeds.json").read_text()) == list(range(2, 52))
    assert (path / "2/original/targets.npz").read_text() == "original-2"
    assert (path / "2/datafarm/trajectory.npz").read_text() == "datafarm-2"


@pytest.mark.parametrize(
    "task,index,shard,expected",
    [
        ("block", 0, 0, "0 --start 10000"),
        ("open_microwave", 1, 4, "3 --start 10080"),
        ("block", 1, 6, "filament bowl --start 13020"),
        ("open_microwave", 2, 14, "filament tabletop --start 14080"),
    ],
)
def test_matched_jobs(tmp_path, task, index, shard, expected):
    here = tmp_path / "examples/franka_fast"
    here.mkdir(parents=True)
    (here / "retention.sh").write_text('echo "$SLURM_ARRAY_TASK_ID $@"')
    (here / "retention_rgb.sh").write_text('echo "$@"')
    methods = ["datafarm", "original", "original_js"]
    directory = tmp_path / "work/droid-replay" / task
    directory.mkdir(parents=True)
    (directory / "variants.txt").write_text("\n".join(methods) + "\n")
    run = f"droid-{methods[index]}-{task}-50-s43-lora64-step750"
    checkpoint = tmp_path / "runs" / run
    checkpoint.mkdir(parents=True)
    (checkpoint / "complete").touch()
    output = subprocess.check_output(
        [
            "bash",
            ROOT / "examples/franka_fast/retention_regularized.sh",
            "matched",
            "750",
            "43",
            task,
        ],
        cwd=tmp_path,
        text=True,
        env=dict(os.environ, SLURM_ARRAY_TASK_ID=str(index * 15 + shard)),
    )
    assert output.strip() == f"{expected} --run {run}"


def test_block_readout_requires_lift_release(tmp_path):
    from retention_long_report import read_task

    for first in range(10000, 10100, 20):
        path = tmp_path / "retention/run" / f"block-{first}"
        path.mkdir(parents=True)
        rows = [
            dict(
                seed=i,
                rig="left" if i % 2 else "right",
                checkpoint="run",
                task="block",
                renderer="classic",
                resolution=[320, 180],
                hybrid=False,
                chunk=8,
                seconds_budget=30,
                success=True,
                reached=True,
                pick_place=False,
                decode_exhausted=False,
                decode_after_success=False,
            )
            for i in range(first, first + 20)
        ]
        (path / "results.json").write_text(json.dumps(rows))
    rows = read_task(tmp_path, "run", "block", expanded=True)
    assert len(rows) == 100 and not any(r["completed"] for r in rows)


def test_matched_contrasts_cluster_training_replicates():
    from original_report import paired_rates

    trials = []
    for step in (0, 750, 3000):
        for method in ("datafarm", "original") if step else ("untuned",):
            for seed in (42, 43) if step else (None,):
                for task in ("block", "bowl", "tabletop"):
                    for i in range(100):
                        trials.append(
                            dict(
                                source="block" if step else "untuned",
                                method=method,
                                step=step,
                                training_seed=seed,
                                task=task,
                                rig="left" if i % 2 else "right",
                                seed=i,
                                completed=(
                                    method == "original" and seed == 42 and task != "tabletop"
                                ),
                            )
                        )
    variants = {"block": ["datafarm", "original"]}
    rates, contrasts = paired_rates(trials, variants)
    pooled = [r for r in rates if r["task"] == "pooled" and r["method"] == "original"][0]
    assert pooled["scenes"] == 200 and pooled["rate"] == 0.25
    contrast = [r for r in contrasts if r["task"] == "pooled" and r["reference"] == "datafarm"][0]
    assert (contrast["delta"], contrast["seed42"], contrast["seed43"]) == (0.25, 0.5, 0)
    assert contrast["lo95"] == contrast["hi95"] == 0.25
    with pytest.raises(ValueError, match="Incomplete"):
        paired_rates(trials[:-1], variants)
