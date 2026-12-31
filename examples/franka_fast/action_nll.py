"""Teacher-force the frozen DROID policy on every saved LoRA training window."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

MICROWAVE = "open_microwave"
SETS = (
    ("original", MICROWAVE, "datafarm"),
    ("original", MICROWAVE, "original"),
    ("original", MICROWAVE, "original_js"),
    ("constant", MICROWAVE, "ocbench"),
    ("constant", MICROWAVE, "tamp"),
    ("constant", MICROWAVE, "datafarm"),
    ("original", "block", "datafarm"),
    ("original", "block", "original"),
)


def action_mask(ids, suffix, prefix_ids, end_ids):
    """Keep only FAST codes, with the teacher-forced context unchanged."""
    pos = np.flatnonzero(suffix)
    if (
        len(pos) <= len(prefix_ids) + len(end_ids)
        or np.any(np.diff(pos) != 1)
        or not np.array_equal(ids[pos[: len(prefix_ids)]], prefix_ids)
        or not np.array_equal(ids[pos[-len(end_ids) :]], end_ids)
    ):
        raise ValueError("Unexpected OpenPI FAST suffix")
    mask = np.zeros_like(suffix, dtype=bool)
    mask[pos[len(prefix_ids) : -len(end_ids)]] = True
    return mask


def windows(root, task, method, codec):
    from study import DROID_ROOT, Run

    run = Run(50, task, method)
    manifest = json.loads(
        (root / "runs" / f"droid-{run.name}-lora64" / "manifest.json").read_text()
    )
    seeds = manifest["seeds"][task]
    if (
        len(set(seeds)) != 50
        or len(seeds) != 50
        or manifest["initialization"] != "pi0_fast_droid"
        or manifest["lora_rank"] != 64
        or manifest["seed"] != 42
    ):
        raise ValueError("Unexpected training manifest")
    files = ((i, seeds[i], path, {}) for i, path in enumerate(run.episodes(root / DROID_ROOT)))
    yield from file_windows(files, task, codec)


def file_windows(files, task, codec):
    import cv2
    from study import HORIZON, OBS_STRIDE, PROMPTS, chunk

    tokenizer = codec.tokenizer._paligemma_tokenizer
    prefix = tokenizer.encode("Action: ")
    end = tokenizer.encode("|", add_eos=True)
    for i, expected, path, fields in files:
        with np.load(path) as f:
            states, actions, ends, frames = (f[k] for k in ("states", "actions", "ends", "frames"))
            seed, rig = int(f["seed"]), str(f["rig"])
        if seed != expected or rig != ("left" if i % 2 else "right"):
            raise ValueError(f"Training selection mismatch at {path}")
        indices = range(0, len(actions), OBS_STRIDE)
        if len(indices) != len(ends) - 1 or len(states) != len(actions):
            raise ValueError(f"Missing observations in {path}")
        for j, t in enumerate(indices):
            rgb = cv2.imdecode(frames[ends[j] : ends[j + 1]], cv2.IMREAD_COLOR)[:, :, ::-1]
            label = chunk(actions, t)
            example = codec.example(PROMPTS[task], (rgb[:, :224], rgb[:, 224:]), states[t], label)
            payload = action_mask(example[3], example[-1], prefix, end)
            yield (
                dict(
                    **fields,
                    index=i,
                    seed=seed,
                    rig=rig,
                    t=t,
                    steps=len(actions),
                    padded=t + HORIZON > len(actions),
                    tokens=int(payload.sum()),
                    suffix_tokens=int(example[-1].sum()),
                ),
                example,
                payload,
            )


def evaluate(index, previous, out, batch_size):
    cohort, task, method = SETS[index]
    root = previous if cohort == "constant" else Path(".")
    dest = out / f"{cohort}-{task}-{method}.csv"
    score_files(dest, lambda codec: windows(root, task, method, codec), batch_size)


def score_files(dest, stream, batch_size=16):
    import jax
    import jax.numpy as jnp
    from dataset import BASE, INITIALIZATION, Codec, batch
    from flax import nnx
    from openpi.models import model, pi0_fast
    from retention import LENGTH
    from study import HORIZON
    from train import initialize

    if INITIALIZATION != "pi0_fast_droid" or jax.default_backend() != "gpu":
        raise ValueError("Expected pi0_fast_droid on GPU")
    print(dest, jax.devices(), flush=True)
    codec = Codec(stats_path=BASE / "assets/droid/norm_stats.json", length=LENGTH)
    graph, params = initialize(LENGTH)

    @jax.jit
    def predict(p, obs, mask):
        # Same causal shift as Pi0FAST.compute_loss. Keep both token reductions.
        net = nnx.merge(graph, p)
        obs = model.preprocess_observation(
            jax.random.key(0), obs, train=False, image_keys=list(obs.images.keys())
        )
        embedded, valid, ar = net.embed_inputs(obs)
        attn = pi0_fast.make_attn_mask(valid, ar)
        h, _, _ = net.PaliGemma.llm(
            embedded_prefix=embedded[:, :-1], mask=attn[:, :-1, :-1], return_prelogits=True
        )
        target = obs.tokenized_prompt[:, 1:]
        logits, _ = net.PaliGemma.llm(pre_logits=h[:, -target.shape[1] :])
        lp = jax.nn.log_softmax(logits, axis=-1)
        loss = -jnp.take_along_axis(lp, target[..., None], axis=-1)[..., 0].astype(jnp.float32)

        def total(which):
            return jnp.sum(jnp.where(which[:, 1:], loss, 0.0), axis=1)

        # A complete conditional sequence includes the end delimiter, excluding "Action: ".
        return jnp.stack(
            [
                total(mask),
                total(obs.token_loss_mask),
                total(jnp.cumsum(mask, axis=1).astype(bool) & obs.token_loss_mask),
            ],
            axis=1,
        )

    @jax.jit
    def reference(p, obs):
        return nnx.merge(graph, p).compute_loss(
            jax.random.key(0), obs, jnp.zeros((len(obs.state), HORIZON, 8)), train=False
        )

    start = time.monotonic()
    records = []

    def flush(items):
        n = len(items)
        meta, examples, masks = zip(*(items + [items[-1]] * (batch_size - n)), strict=True)
        obs = batch(examples, droid=True)
        mask = np.stack(masks)
        result = np.asarray(predict(params, obs, mask))
        if not records:
            for col, which in [(0, mask), (1, obs.token_loss_mask)]:
                expected = np.asarray(reference(params, obs.replace(token_loss_mask=which)))
                np.testing.assert_allclose(
                    result[:, col] / np.sum(which, axis=1), expected, atol=0.002, rtol=0.006
                )
            print("Checked FAST and full suffix loss against OpenPI", flush=True)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite NLL")
        for row, (action, suffix, sequence) in zip(meta[:n], result[:n], strict=True):
            records.append(dict(**row, action_nll=action, suffix_nll=suffix, sequence_nll=sequence))
        if len(records) % (batch_size * 50) == 0:
            print(len(records), round(time.monotonic() - start, 2), flush=True)
        items.clear()

    items = []
    for item in stream(codec):
        items.append(item)
        if len(items) == batch_size:
            flush(items)
    if items:
        flush(items)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(dest)
    print(dest, len(records), time.monotonic() - start, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=int, choices=range(len(SETS)))
    p.add_argument("--previous", type=Path, default=Path("../franka-fast-retention-constant"))
    p.add_argument("--out", type=Path, default=Path("action-nll"))
    p.add_argument("--batch-size", type=int, default=16)
    evaluate(**vars(p.parse_args()))
