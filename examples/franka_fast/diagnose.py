"""Compare unadapted FAST checkpoints on identical training-format observations."""

import contextlib
import io
import json
from collections import Counter

import jax
import jax.numpy as jnp
import numpy as np
from dataset import BASE, LENGTH, Codec, Demonstrations
from flax import nnx
from openpi.models import model, pi0_fast
from study import GRID, HORIZON


def test():
    codec = Codec()
    data = Demonstrations(GRID[0], codec)
    count = 0
    for run in GRID[:15]:
        source = Demonstrations(run, codec)
        for _ in range(32):
            *_, ids, mask, ar, loss = source.sample()
            codec.decode(ids[loss])
            count += 1
    print("Round-trip successful", count, flush=True)
    obs = data.next_batch()
    obs = obs.replace(
        tokenized_prompt=jnp.where(obs.token_loss_mask, 0, obs.tokenized_prompt),
        tokenized_prompt_mask=obs.tokenized_prompt_mask & ~obs.token_loss_mask,
        token_ar_mask=np.zeros_like(obs.token_ar_mask),
        token_loss_mask=np.zeros_like(obs.token_loss_mask),
    )
    config = pi0_fast.Pi0FASTConfig(action_dim=8, action_horizon=HORIZON, max_token_len=LENGTH)

    @jax.jit
    def predict(graph_params, inputs):
        return nnx.merge(graph, graph_params).sample_actions(
            jax.random.key(0), inputs, max_decoding_steps=256
        )

    for path in (BASE.with_name("pi0_fast_base"), BASE.with_name("pi0_fast_droid")):
        weights = model.restore_params(path / "params", dtype=jnp.float32)
        graph, params = nnx.split(config.load(weights, remove_extra_params=False))
        for padding in [False, True]:
            inputs = obs
            if padding:
                images = dict(obs.images, base_1_rgb=np.full_like(obs.images["base_0_rgb"], -1.0))
                masks = dict(obs.image_masks, base_1_rgb=obs.image_masks["base_0_rgb"])
                inputs = obs.replace(images=images, image_masks=masks)
            chunks = np.array(predict(params, inputs))
            counts = Counter()
            for row in chunks:
                with contextlib.redirect_stdout(io.StringIO()) as stream:
                    try:
                        codec.decode(row)
                        counts["valid"] += 1
                    except ValueError:
                        counts[
                            stream.getvalue().splitlines()[0]
                            if stream.getvalue()
                            else "missing payload"
                        ] += 1
            print(path.name, padding, json.dumps(counts), flush=True)
        del params, weights


if __name__ == "__main__":
    test()
