"""Cartesian primitives adapted from OCBench cube, drawer and primitive (MIT).

See licenses/OCBench.txt. Poses use the Robotiq pinch site. The local +Z axis
points into the work surface. Gripper targets run from 0 (open) to 1 (closed).
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation, Slerp

DOWN = Rotation.from_rotvec([np.pi, 0, 0])
NOMINAL = -np.pi / 2


@dataclass(frozen=True)
class Pose:
    xyz: np.ndarray
    rotation: Rotation

    @property
    def yaw(self):
        x = self.rotation.as_matrix()[:, 0]
        return np.arctan2(x[1], x[0])


def pose(xyz, yaw=NOMINAL, tilt=(0, 0)):
    return Pose(np.asarray(xyz), Rotation.from_euler("xyz", [*tilt, yaw]) * DOWN)


@dataclass(frozen=True)
class Frame:
    name: str
    dt: float
    target: Pose
    grip: float = 0
    stop: bool = False
    gate: bool = False


# Omit one component at a time. Even disabled perturbations consume their
# original draws so an ablation leaves all later random choices paired.
ABLATIONS = (
    "flip",
    "yaw",
    "tilt",
    "drift",
    "offset",
    "depth",
    "spacing",
    "noise",
    "arc",
    "jitter",
    "release",
    "linear",
    "ease",
    "stops",
    "gate",
    "speed",
    "rotation",
    "return",
)


class Plan:
    def __init__(self, frames, rng, *, jitter=0.03, curves=None, speed=0.3, omit=None):
        self.omit = omit
        self.frames = frames
        self.names = [f.name for f in frames]
        points = np.stack([f.target.xyz for f in frames])
        times = np.cumsum([f.dt for f in frames], dtype=float)
        times[1:] += rng.uniform(-jitter, jitter, len(times) - 1) * (omit != "jitter")
        minimum = 1.875 * np.linalg.norm(np.diff(points, axis=0), axis=1) / speed
        if omit == "speed":
            minimum[:] = 0
        self.times = np.r_[0, np.cumsum(np.maximum(np.diff(times), minimum))]
        slopes = np.zeros_like(points, dtype=float)
        slopes[1:-1] = (points[2:] - points[:-2]) / (self.times[2:] - self.times[:-2])[:, None]
        for i, f in enumerate(frames):
            if f.stop and omit != "stops":
                slopes[i] = 0
        self.spline = CubicHermiteSpline(self.times, points, slopes)
        self.rotations = Slerp(
            np.arange(len(frames)), Rotation.concatenate([f.target.rotation for f in frames])
        )
        self.curves = curves or {}

    def sample(self, times):
        t = np.clip(np.atleast_1d(times), 0, self.times[-1])
        i = np.searchsorted(self.times[1:-1], t, side="right")
        u = (t - self.times[i]) / (self.times[i + 1] - self.times[i])
        if self.omit == "linear":
            points = np.stack([f.target.xyz for f in self.frames])
            xyz = points[i] + u[:, None] * (points[i + 1] - points[i])
        else:
            xyz = self.spline(t)
        for name, (a, b) in self.curves.items():
            mask = i == self.names.index(name)
            v = u[mask, None]
            xyz[mask, :2] += 16 * v**2 * (1 - v) ** 2 * ((1 - v) * a + v * b)
        phase = i + np.clip(u if self.omit == "ease" else u**3 * (10 - 15 * u + 6 * u * u), 0, 1)
        grip = np.interp(phase, np.arange(len(self.frames)), [f.grip for f in self.frames])
        return xyz, self.rotations(phase), grip


def nearest(yaw, current, order):
    step = 2 * np.pi / order
    return yaw + step * np.round((current - yaw) / step)


def pick_place(rng, initial, final, source, goal, *, order=4, retry=0, insert=None):
    """Use object-aligned grasp frames. Optional insertion follows a horizontal peg."""
    rand = rng.uniform
    scale = 0.75**retry
    hold = rng.random() < 0.4 * scale
    offset = nearest(source.yaw, initial.yaw, order) - source.yaw
    if order == 4:
        offset += rng.choice([-1, 0, 1], p=[0.15, 0.7, 0.15]) * np.pi / 2
    offset += rand(-0.04, 0.04) * scale
    yaw, drop_yaw = source.yaw + offset, goal.yaw + offset
    angle = rand(-np.pi, np.pi)
    # A mug must stay upright for the peg to pass through its handle.
    tilt = (
        rand(0, np.deg2rad(25 if insert is None else 5))
        * scale
        * np.array([np.cos(angle), np.sin(angle)])
    )
    drop_tilt = 0.2 * tilt + rand(-0.06, 0.06, 2) * scale
    pick = pose(source.xyz, yaw, tilt)
    up = -pick.rotation.as_matrix()[:, 2]
    angle = rand(-np.pi, np.pi)
    lateral = pick.rotation.apply([np.cos(angle), np.sin(angle), 0])
    shift = rand(0, 0.006) * scale * lateral
    start = Pose(source.xyz + rand(0, 0.012) * scale * up - shift, pick.rotation)
    end = pose(
        source.xyz + rand(-0.004, 0.006) * scale * up + shift,
        yaw + rand(-0.06, 0.06) * scale,
        tilt + rand(-0.035, 0.035, 2) * scale,
    )
    above = Pose(start.xyz + rand(0.06, 0.22) * up, pick.rotation)
    drop = pose(goal.xyz, drop_yaw, drop_tilt)
    forward = np.array([np.cos(drop_yaw), np.sin(drop_yaw)])
    side = np.array([-forward[1], forward[0]])
    xy = rand(-0.02, 0.02) * forward + rng.choice([-1, 1]) * rand(0.016, 0.06) * side
    pre = Pose(goal.xyz + np.r_[xy * scale, rand(0.06, 0.22)], drop.rotation)
    if insert is not None:
        pre = Pose(np.asarray(insert), drop.rotation)

    delta = pre.xyz - above.xyz
    norm = np.linalg.norm(delta[:2])
    if norm > 1e-6:
        side = np.array([-delta[1], delta[0]]) / norm
    alpha = 1 + rand(0.15, 0.35) * scale if rng.random() < 0.35 else 0.5 + rand(-0.08, 0.08) * scale
    mid = above.xyz + alpha * delta
    mid[:2] += scale * (rng.choice([-1, 1]) * rand(0.04, 0.14) * side + rand(-0.02, 0.02, 2))
    mid[2] = max(above.xyz[2], pre.xyz[2]) + rand(0.03, 0.12)
    mid = np.clip(mid, [0.26, -0.35, 0.1], [0.60, 0.35, 0.38])
    turn = (drop_yaw - yaw + np.pi) % (2 * np.pi) - np.pi
    carry = pose(
        mid,
        yaw + alpha * turn + rand(-0.4, 0.4) * scale,
        (1 - alpha) * tilt + alpha * drop_tilt + rand(-0.05, 0.05, 2) * scale,
    )
    early = rng.random() < (0.65 if hold else 0.1)
    frames = [
        Frame("initial", 0, initial),
        Frame("pick", 1, above, gate=True),
        Frame("pick_start", 1.8, start, float(early and not hold)),
        Frame("pick_end", rand(0.75, 1.25), end, float(early or not hold)),
    ]
    if hold:
        frames.append(Frame("pick_hold", rand(0.1, 0.22), end, 1, stop=True))
    curved = ["pick", frames[-1].name, "place", "place_end"]
    retreat = pre
    if insert is not None:
        curved = curved[:2]
        retreat = Pose(drop.xyz + [0, 0, 0.11], drop.rotation)
    frames.extend(
        [
            Frame("postpick", rand(0.75, 1.05), above, 1),
            Frame("carry", 1, carry, 1),
            Frame("place", 1, pre, 1, stop=insert is not None, gate=True),
            Frame("place_start", 1.5, drop, 1, stop=True),
            Frame("place_end", rand(0.75, 1.1), drop, stop=True),
            Frame("postplace", rand(0.8, 1.15), retreat),
            Frame("final", 1, final),
        ]
    )
    curves = {name: rand(-0.025, 0.025, (2, 2)) * scale for name in curved}
    return Plan(frames, rng, curves=curves)


def articulate(rng, initial, final, handle, *, hinge=False, omit=None):
    """Drawer primitive with handle(fraction) supplying slide or hinge kinematics."""
    rand = rng.uniform
    if omit is not None and (not hinge or omit not in ABLATIONS):
        raise ValueError("Expected a single microwave ablation")
    start, goal = handle(0), handle(1)
    offset = nearest(start.yaw, initial.yaw, 2) - start.yaw
    flip = rng.choice([0, np.pi], p=[0.85, 0.15]) * (omit != "flip")
    offset += flip + rand(-0.08, 0.08) * (omit != "yaw")
    tilt = rand(-0.06, 0.06, 2) * (omit != "tilt")
    move_tilt = 0.7 * tilt + rand(-0.04, 0.04, 2)
    turn = rand(-0.04, 0.04)
    if omit == "drift":
        move_tilt, turn = tilt, 0.0

    def perturbed(p, yaw, tilt):
        # Perturb the asset-specific grasp in its own frame.
        return p.rotation * Rotation.from_euler("xyz", [*tilt, -yaw])

    grasp = Pose(start.xyz, perturbed(start, offset, tilt))
    move = Pose(goal.xyz, perturbed(goal, offset + turn, move_tilt))
    delta = (goal.xyz - start.xyz)[:2]
    direction = delta / np.linalg.norm(delta)
    side = np.array([-direction[1], direction[0]])
    sign = rng.choice([-1, 1])

    def above(p):
        xy = sign * rand(0.015, 0.04) * side + rand(-0.015, 0.015) * direction
        distance = rand(0.09, 0.14)
        if omit == "offset":
            xy[:] = 0
        if omit == "depth":
            distance = 0.115
        return Pose(p.xyz + np.r_[xy, 0] - distance * p.rotation.as_matrix()[:, 2], p.rotation)

    frames = [
        Frame("initial", 0, initial),
        Frame("approach", 1, above(grasp), gate=omit != "gate"),
        Frame("grasp_start", 0.5, grasp, stop=True, gate=omit != "gate"),
        Frame("grasp_end", 0.5, grasp, 1, stop=True),
    ]
    n = 3 if hinge else rng.integers(1, 3)
    fractions = np.linspace(0, 1, n + 2)[1:-1] + rand(-0.08, 0.08, n) * (omit != "spacing")
    for i, u in enumerate(np.clip(fractions, 0.2, 0.8)):
        p = handle(u)
        center = (1 - u) * start.xyz + u * goal.xyz if omit == "arc" else p.xyz
        residual = np.r_[side * rand(-0.005, 0.005), rand(-0.003, 0.006)]
        mid = Pose(
            center + residual * (omit != "noise"),
            perturbed(
                p,
                offset + u * turn + rand(-0.04, 0.04) * (omit != "noise"),
                (1 - u) * tilt + u * move_tilt + rand(-0.02, 0.02, 2) * (omit != "noise"),
            ),
        )
        frames.append(Frame(f"move_{i}", 1.15 if hinge else 0.5, mid, 1))
    frames.extend(
        [
            Frame("move", 1.15 if hinge else 0.5, move, 1, stop=True),
            Frame("release", rand(0.3, 0.7), move, stop=True),
            Frame("clearance", 0.5, above(move)),
            Frame("final", 1, final),
        ]
    )
    if omit == "release":
        frames[-3] = replace(frames[-3], dt=0.5)
    if omit == "return":
        frames[-1] = replace(frames[-1], target=frames[-2].target)
    # Side grasps can rotate the wrist by half a turn even on short approaches.
    # Allow 1.1 rad/s peak rotation for the quintic entry and exit.
    for i in () if omit == "rotation" else (1, len(frames) - 1):
        turn = frames[i - 1].target.rotation.inv() * frames[i].target.rotation
        frames[i] = replace(frames[i], dt=max(1, 1.875 * turn.magnitude() / 1.1))
    return Plan(frames, rng, jitter=0.1, omit=omit)
