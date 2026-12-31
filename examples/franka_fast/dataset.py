"""Identical observation, normalization and FAST targets for all three generators."""

import json
from pathlib import Path

import cv2
import numpy as np
from openpi.models.model import Observation
from openpi.models.tokenizer import FASTTokenizer
from study import DROID_ROOT, HORIZON, HZ, OBS_STRIDE, PROMPTS, ROOT, chunk, initialization

# Separate experiment roots share the same token targets and normalization.
INITIALIZATION = initialization(Path.cwd())
BASE = Path("cache/checkpoints") / INITIALIZATION
STATS = BASE.with_name("pi0_fast_base") / "assets/droid/norm_stats.json"
HUMAN = Path("../../shared/datasets/droid-toys")
LENGTH = 180
BATCH = 8


class Codec:
    def __init__(self, *, stats_path=STATS, length=LENGTH):
        self.tokenizer = FASTTokenizer(length, "cache/fast")
        stats = json.loads(stats_path.read_text())["norm_stats"]
        self.bounds = {
            key: np.array([v["q01"][:8], v["q99"][:8]], dtype=np.float32)
            for key, v in stats.items()
        }

    def normalize(self, value, key):
        lo, hi = self.bounds[key]
        return 2 * (value - lo) / (hi - lo + 1e-6) - 1

    def decode(self, tokens):
        actions = self.tokenizer.extract_actions(tokens.astype(np.int32), HORIZON, 8)
        # OpenPI and the FAST processor use an all-zero normalized chunk
        # as the sentinel for a missing action payload or invalid DCT shape.
        # Detect it before de-normalization introduces offsets and epsilon.
        if not np.any(actions):
            raise ValueError("FAST decoder returned its failure sentinel")
        lo, hi = self.bounds["actions"]
        return lo + (actions + 1) * (hi - lo + 1e-6) / 2

    def example(self, prompt, images, state, actions=None):
        state = self.normalize(state, "state")
        if actions is not None:
            actions = self.normalize(actions, "actions")
        ids, mask, ar, loss = self.tokenizer.tokenize(prompt, state, actions)
        if mask[-1]:
            raise ValueError(f"Check FAST token capacity for {prompt}")
        return (*images, state, ids.astype("i"), mask, ar.astype("i"), loss)


def batch(examples, *, droid=False):
    base, wrist, s, tokens, mask, ar, loss = map(np.stack, zip(*examples, strict=True))
    images = dict(base_0_rgb=base, wrist_0_rgb=wrist)
    if droid:
        # OpenPI's DroidInputs for FAST leaves the black second view unmasked.
        images = dict(base_0_rgb=base, base_1_rgb=np.zeros_like(base), wrist_0_rgb=wrist)
    return Observation.from_dict(
        dict(
            image=images,
            image_mask={k: np.ones(len(s), bool) for k in images},
            state=s,
            tokenized_prompt=tokens,
            tokenized_prompt_mask=mask,
            token_ar_mask=ar,
            token_loss_mask=loss,
        )
    )


class Demonstrations:
    def __init__(self, run, codec, *, droid=False, seed=42, root=Path(".")):
        self.codec = codec
        self.droid = droid
        self.rng = np.random.default_rng(seed)
        self.episodes = []
        self.seeds = {}
        for path in run.episodes(root / (DROID_ROOT if droid else ROOT)):
            task = path.parent.name
            with np.load(path) as f:
                if droid and str(f["rig"]) != ("left" if int(path.stem) % 2 else "right"):
                    raise ValueError("Unexpected DROID camera selection")
                self.seeds.setdefault(task, []).append(int(f["seed"]))
                self.episodes.append(
                    (PROMPTS[task], f["states"], f["actions"], f["ends"], f["frames"])
                )
        if any(len(set(v)) != run.budget for v in self.seeds.values()):
            raise ValueError("Duplicate trajectory")

    def sample(self):
        # Uniform over tasks, then demonstrations, then observation times.
        prompt, states, actions, ends, frames = self.episodes[self.rng.integers(len(self.episodes))]
        i = self.rng.integers(len(ends) - 1)
        rgb = cv2.imdecode(frames[ends[i] : ends[i + 1]], cv2.IMREAD_COLOR)[:, :, ::-1]
        index = i * OBS_STRIDE
        return self.codec.example(
            prompt, (rgb[:, :224], rgb[:, 224:]), states[index], chunk(actions, index)
        )

    def next_batch(self):
        return batch((self.sample() for _ in range(BATCH)), droid=self.droid)


def human_batches(codec, *, quick=False, droid=False):
    """Equal episode weight, 16 evenly spaced windows per DROID episode."""
    import pyarrow.parquet as pq

    rows = pq.read_table(HUMAN / "data").to_pydict()
    prompts = pq.read_table(HUMAN / "meta/tasks.parquet").to_pydict()
    names = dict(zip(prompts["task_index"], prompts["__index_level_0__"], strict=True))
    cameras = [
        np.memmap(
            HUMAN / "frame_cache_224" / f"observation.images.{cam}.u8",
            mode="r",
            dtype=np.uint8,
            shape=(len(rows["index"]), 224, 224, 3),
        )
        for cam in ("exterior_1_left", "wrist_left")
    ]
    states = np.asarray(rows["observation.state"], np.float32)
    grip = np.asarray(rows["action"], np.float32)[:, -1]
    episodes = np.asarray(rows["episode_index"])
    for episode in np.unique(episodes):
        ix = np.flatnonzero(episodes == episode)
        ix = ix[np.argsort(np.asarray(rows["frame_index"])[ix])]
        assert len(ix) > HORIZON and np.all(np.diff(np.asarray(rows["frame_index"])[ix]) == 1)
        # Use measured inter-frame velocities on both sides of the domain shift.
        actions = np.column_stack((np.diff(states[ix, :7], axis=0) * HZ, grip[ix[:-1]]))
        name = names[rows["task_index"][ix[0]]]
        for group in np.linspace(0, len(actions) - HORIZON, 16, dtype=int).reshape(-1, BATCH):
            examples = []
            for i in group:
                frame = rows["index"][ix[i]]
                examples.append(
                    codec.example(
                        name,
                        (c[frame] for c in cameras),
                        states[ix[i]],
                        actions[i : i + HORIZON],
                    )
                )
            yield int(episode), name, batch(examples, droid=droid)
            if quick:
                return
