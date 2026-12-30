import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def examples(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.syspath_prepend(str(root / "franka_fast"))


def test_interpolation_direction_and_shape():
    from regularization import MIXES, interpolate, soup_name

    base = {"w": jnp.array([1.0, 2.0])}
    tuned = {"w": jnp.array([5.0, -2.0])}
    for i, mix in enumerate((0.0, *MIXES, 1.0)):
        np.testing.assert_array_equal(interpolate(base, tuned, mix)["w"], [1 + i, 2 - i])
    assert soup_name("step3000", 0.25) == "step3000-mix25"
    with pytest.raises(ValueError):
        soup_name(None, 0.25)
    with pytest.raises(ValueError):
        interpolate(base, {"w": jnp.zeros(1)}, 0.5)
    with pytest.raises(ValueError):
        interpolate(base, tuned, -0.5)


def test_adapter_gradients_and_checkpoint(tmp_path):
    from regularization import adapter_snapshot, init_adapters, merge_adapters

    layers = {
        "attn": {
            "q_einsum": {"w": jnp.ones((2, 3, 8, 5))},
            "kv_einsum": {"w": jnp.ones((2, 2, 1, 8, 5))},
            "attn_vec_einsum": {"w": jnp.ones((2, 3, 5, 8))},
        },
        "mlp": {"gating_einsum": jnp.ones((2, 2, 8, 16)), "linear": jnp.ones((2, 16, 8))},
    }
    base = {"PaliGemma": {"llm": {"layers": layers}, "img": jnp.ones(3)}}
    factors = init_adapters(base, 4, jax.random.key(42))
    assert len(factors) == 10
    merged = merge_adapters(base, factors, 4)
    for w in jax.tree.leaves(merged):
        np.testing.assert_array_equal(w, 1)

    def loss(p):
        return sum(w.sum() for w in jax.tree.leaves(merge_adapters(base, p, 4)))

    grads = jax.jit(jax.grad(loss))(factors)
    for k, v in grads.items():
        assert bool(jnp.any(v)) == k.endswith("_b")
    updated = jax.tree.map(lambda w, g: w - g * 0.1, factors, grads)
    assert loss(updated) < loss(factors)
    adapter_snapshot(tmp_path / "lora4", {"lora_rank": 4}, updated, 750)
    path = tmp_path / "lora4-step750"
    assert (path / "complete").exists()
    assert json.loads((path / "manifest.json").read_text())["steps"] == 750
    with np.load(path / "adapters.npz") as archive:
        restored = merge_adapters(base, dict(archive), 4)
    for w, r in zip(jax.tree.leaves(base), jax.tree.leaves(restored), strict=True):
        np.testing.assert_array_equal(w, 1)
        assert bool(jnp.any(w != r)) == (w.ndim > 1)
    with pytest.raises(ValueError):
        merge_adapters(base, factors, 16)


def test_report_compares_each_variant_to_the_matching_step(tmp_path, monkeypatch):
    import regularization_report as report

    variants = list(report.variants())
    assert len(variants) == len({v[-1] for v in variants}) == 37
    assert sum(v[2] == "lora" for v in variants) == 18
    assert sum(v[2] == "soup" for v in variants) == 9
    selected = [v for v in variants if v[1] in (0, 1000, 3000) and v[0] in ("untuned", "ocbench")]
    monkeypatch.setattr(report, "variants", lambda: iter(selected))

    def fake_task(root, run, task, *, expanded, mix):
        assert expanded
        if run.endswith("mix75") and task == "tabletop":
            return None
        if mix is not None:
            assert run.endswith(f"mix{int(mix * 100)}")
        count = (
            3 if run == "untuned" else 1 if run.endswith(("long-step3000", "early-step1000")) else 2
        )
        return [
            dict(
                task=task,
                seed=seed,
                rig="left" if seed % 2 else "right",
                completed=seed < count,
                exhausted=seed == 0,
                after_success=seed == 0,
            )
            for seed in range(4)
        ]

    monkeypatch.setattr(report, "read_task", fake_task)
    monkeypatch.setattr(report, "check_training", lambda *args: None)
    summary, trials = report.collect(tmp_path, partial=True)
    pooled = [r for r in summary if r["task"] == "pooled"]
    assert len(pooled) == len(selected) - 1
    assert len(trials) == len(selected) * 12 - 4
    assert not any(r["mix"] == 0.75 for r in pooled)
    for r in pooled:
        if r["kind"] in ("untuned", "full"):
            continue
        assert r["delta_vs_untuned"] == -0.25
        assert r["delta_vs_full"] == 0.25
        assert r["after_success"] == 2
    with pytest.raises(ValueError, match="Missing batches"):
        report.collect(tmp_path)


def test_validate_allocation_of_regularization_batches(tmp_path):
    import os
    import subprocess

    from regularization_report import LORA_STEPS, SOUP_STEPS, full_name, variants

    script = Path(__file__).resolve().parents[1] / "examples/franka_fast/retention_regularized.sh"
    stub = tmp_path / "examples/franka_fast"
    stub.mkdir(parents=True)
    (stub / "retention.sh").write_text('echo "$SLURM_ARRAY_TASK_ID $*"')
    (stub / "retention_rgb.sh").write_text('echo "$*"')
    expected = set()
    for method, step, kind, mix, _, run in variants():
        if kind not in ("soup", "lora"):
            continue
        parent = full_name(method, step) if mix else run
        folder = tmp_path / "runs" / parent
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "complete").touch()
        args = f"--run {parent}" + (f" --mix {mix}" if mix else "")
        for task, start in (("3", 10000), ("filament bowl", 13000), ("filament tabletop", 14000)):
            for first in range(start, start + 100, 20):
                expected.add(f"{task} --start {first} {args}")
    actual = {
        subprocess.check_output(
            ["bash", script, kind, str(step)],
            cwd=tmp_path,
            env=dict(os.environ, SLURM_ARRAY_TASK_ID=str(index)),
            text=True,
        ).strip()
        for kind, steps in (("soup", SOUP_STEPS), ("lora", LORA_STEPS))
        for step in steps
        for index in range(135)
    }
    assert len(expected) == 405
    assert actual == expected


def test_regularized_audit_only_checks_new_placement_variants():
    pytest.importorskip("mujoco")
    from retention_grasp_check import placements

    rows = [
        dict(
            step=750,
            kind=kind,
            run=kind,
            task=task,
            seed="13000",
            completed="True",
            exhausted="False",
        )
        for kind in ("full", "soup", "lora")
        for task in ("open_microwave", "bowl")
    ]
    selected = list(placements(rows, regularized=True))
    assert [(row["run"], row["task"]) for row in selected] == [("soup", "bowl"), ("lora", "bowl")]
