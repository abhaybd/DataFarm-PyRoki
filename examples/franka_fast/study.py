"""Fixed experiment grid, action clock and observation mapping."""

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

PROMPTS = {
    "block": "place the red block on the green disc",
    "bowl": "put the red brick in the bowl",
    "open_drawer": "open the top drawer",
    "open_microwave": "open the microwave",
    "mug": "hang the mug on the upper left branch of the mug tree",
}
METHODS = ("ocbench", "datafarm", "tamp")
# Labels for the rerun that keeps the original OCBench and fixed-clock TAMP controls.
FAITHFUL_LABELS = {"datafarm": "Faithful DATAFARM", "tamp": "Fixed-time TAMP"}
BUDGETS = (10, 25, 50, 100)
HZ = 15
HORIZON = 10
OBS_STRIDE = 3
EVAL_START = 10000
ROOT = Path("work/fast-v4")
DROID_ROOT = Path("work/retention-fast")


@dataclass(frozen=True)
class Run:
    budget: int
    task: str
    method: str

    @property
    def tasks(self):
        return tuple(PROMPTS) if self.task == "all" else (self.task,)

    @property
    def name(self):
        return f"{self.method}-{self.task}-{self.budget}"

    def episodes(self, root=ROOT):
        for task in self.tasks:
            for i in range(self.budget):
                yield root / self.method / task / f"{i:03}.npz"


GRID = tuple(Run(*key) for key in product(BUDGETS, (*PROMPTS, "all"), METHODS))
# Historical ablation identifiers for reporting and video replay only.
TIMING_METHODS = ("datafarm", "datafarm_tiptop")
TIMING_GRID = tuple(Run(*key) for key in product(BUDGETS, (*PROMPTS, "all"), TIMING_METHODS))


def initialization(root):
    path = root / "initialization.txt"
    value = path.read_text().strip() if path.exists() else "pi0_fast_base"
    if value not in ("pi0_fast_base", "pi0_fast_droid"):
        raise ValueError(f"Unknown π0-FAST initialization {value}")
    return value


def state(q):
    # Robotiq 2F-85 driver angle, averaged over the mimic pair. Closed = 1.
    grip = np.clip((q[..., 7] + q[..., 11]) / 1.6, 0, 1)
    return np.concatenate((q[..., :7], grip[..., None]), axis=-1)


def controls(q, ctrl, dt):
    """15 Hz joint velocities and absolute gripper commands, from 50 Hz rollouts."""
    if len(q) != len(ctrl) + 1 or not np.isclose(dt, 0.02):
        raise ValueError("Expected 50 Hz Franka trace")
    ticks = np.rint(np.arange(int(len(ctrl) * dt * HZ) + 1) / (HZ * dt)).astype(int)
    s = state(q[ticks])
    v = np.diff(s[:, :7], axis=0) / (np.diff(ticks) * dt)[:, None]
    actions = np.column_stack((v, ctrl[ticks[1:] - 1, 7] / 255))
    return ticks[:-1], s[:-1].astype("f"), actions.astype("f")


def chunk(actions, start):
    return actions[np.minimum(start + np.arange(HORIZON), len(actions) - 1)]


MAX_RESAMPLES = 3
RETRY_TEMPERATURE = 0.4


def sample_chunks(active, predict, decode):
    """Freeze successes and retry only malformed FAST sequences at the same observation.

    predict(indices, attempt, temperature) receives the original batch indices.
    The result maps each active index to its chunk (None on exhaustion) and
    number of additional draws. No simulator transitions occur in this loop.
    """
    pending = list(active)
    result = {}
    for attempt in range(MAX_RESAMPLES + 1):
        if not pending:
            break
        tokens = predict(pending, attempt, RETRY_TEMPERATURE if attempt else 0.0)
        failed = []
        for index, ids in zip(pending, tokens, strict=True):
            try:
                actions = decode(ids)
                if actions.shape != (HORIZON, 8) or not np.isfinite(actions).all():
                    raise ValueError("Invalid action chunk")
            except (ValueError, IndexError, OverflowError):
                failed.append(index)
                actions = None
            result[index] = (actions, attempt)
        pending = failed
    return result
