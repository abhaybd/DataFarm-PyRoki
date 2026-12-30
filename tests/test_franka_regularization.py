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
