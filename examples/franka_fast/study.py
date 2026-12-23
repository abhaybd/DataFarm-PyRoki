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
BUDGETS = (10, 25, 50, 100)
HZ = 15
HORIZON = 10
OBS_STRIDE = 3
EVAL_START = 10000
ROOT = Path("work/fast-v1")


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

    def episodes(self):
        for task in self.tasks:
            for i in range(self.budget):
                yield ROOT / self.method / task / f"{i:03}.npz"


GRID = tuple(Run(*key) for key in product(BUDGETS, (*PROMPTS, "all"), METHODS))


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
