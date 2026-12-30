"""Weight interpolation and low-rank updates for the DROID retention experiment."""

MIXES = (0.25, 0.5, 0.75)
RANKS = (4, 16, 64)


def soup_name(run, mix):
    if not run or mix not in MIXES:
        raise ValueError("Expected a fine-tuned checkpoint and a supported mixture")
    return f"{run}-mix{int(100 * mix)}"


def interpolate(base, tuned, mix):
    """Mix corresponding FP32 weights before OpenPI's usual inference casts."""
    import jax

    if not 0 <= mix <= 1:
        raise ValueError("Expected a convex combination")

    def combine(a, b):
        if a.shape != b.shape:
            raise ValueError("Incompatible weight shapes")
        return (1 - mix) * a + mix * b

    return jax.tree.map(combine, base, tuned)


# OpenPI Gemma FAST uses the final two axes of each scanned projection.
# All leading axes (layers, heads, K/V and gates) have independent factors.
PROJECTIONS = {
    "query": ("attn", "q_einsum", "w"),
    "kv": ("attn", "kv_einsum", "w"),
    "output": ("attn", "attn_vec_einsum", "w"),
    "gate": ("mlp", "gating_einsum"),
    "down": ("mlp", "linear"),
}
LORA_STEPS = (750, 3000)


def init_adapters(weights, rank, key):
    """Start at exactly the untuned policy with zero B and normal A."""
    import jax
    import jax.numpy as jnp

    if rank not in RANKS:
        raise ValueError(f"Unsupported rank {rank}")
    factors = {}
    for index, (name, path) in enumerate(PROJECTIONS.items()):
        w = weights["PaliGemma"]["llm"]["layers"]
        for k in path:
            w = w[k]
        shape = (*w.shape[:-1], rank)
        factors[name + "_a"] = 0.01 * jax.random.normal(jax.random.fold_in(key, index), shape)
        factors[name + "_b"] = jnp.zeros((*w.shape[:-2], rank, w.shape[-1]), dtype=jnp.float32)
    return factors


def merge_adapters(weights, factors, rank):
    """Apply W + AB with alpha=rank. Keep the frozen parameter tree unchanged."""
    import jax

    merged = jax.tree.map(lambda x: x, weights)
    for name, path in PROJECTIONS.items():
        node = merged["PaliGemma"]["llm"]["layers"]
        for k in path[:-1]:
            node = node[k]
        w = node[path[-1]]
        a, b = factors[name + "_a"], factors[name + "_b"]
        if a.shape != (*w.shape[:-1], rank) or b.shape != (*w.shape[:-2], rank, w.shape[-1]):
            raise ValueError(f"Wrong LoRA shape for {name}")
        node[path[-1]] = w + a @ b
    return merged


def adapter_snapshot(directory, manifest, factors, step):
    import json

    import numpy as np

    folder = directory.with_name(f"{directory.name}-step{step}")
    folder.mkdir()
    np.savez(folder / "adapters.npz", **{k: np.asarray(v) for k, v in factors.items()})
    metadata = dict(manifest, run=folder.name, steps=step, parent=directory.name)
    (folder / "manifest.json").write_text(json.dumps(metadata, indent=2))
    (folder / "complete").touch()
    print("Saved", folder.name, flush=True)
