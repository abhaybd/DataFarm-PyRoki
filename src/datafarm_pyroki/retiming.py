"""Standalone JAX trajectory segment timing, ported from TiPToP 013c27a4.

TiPToP algorithm attribution: Copyright (c) 2025 TiPToP Contributors (MIT).
See licenses/TIPTOP.txt. This implementation has no TiPToP/cuRobo/PyTorch dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .embodiment import JointMap
from .encoder import MotionEncoder


@dataclass(frozen=True)
class RetimeConfig:
    """Static optimizer settings. Durations are seconds; speeds use model joint units/s."""

    knots: int = 64
    starts: int = 16
    iterations: int = 500
    profile_rail: float = 1.0
    profile_learning_rate: float = 0.08
    duration_learning_rate: float = 0.0375  # fraction of allowed span range per Adam step
    boundary_weight: float = 50.0
    min_duration: float = 0.8
    max_duration: float = 20.0
    min_duration_multiplier: float = 0.2
    max_duration_multiplier: float = 2.0
    smoothing: float = 3e-4

    def __post_init__(self):
        if any(
            not isinstance(x, int) or isinstance(x, bool) or x < lo
            for x, lo in ((self.knots, 3), (self.starts, 1), (self.iterations, 1))
        ):
            raise ValueError("knots >= 3, starts >= 1 and iterations >= 1 must be integers")
        positive = (
            self.profile_rail,
            self.profile_learning_rate,
            self.duration_learning_rate,
            self.min_duration,
            self.max_duration,
            self.min_duration_multiplier,
            self.max_duration_multiplier,
        )
        if not all(np.isfinite(x) and x > 0 for x in positive):
            raise ValueError(
                "Retiming scales, rates and duration bounds must be positive and finite"
            )
        if self.max_duration < self.min_duration:
            raise ValueError("max_duration must be at least min_duration")
        if self.min_duration_multiplier > self.max_duration_multiplier:
            raise ValueError("Duration multipliers must be ordered")
        weights = (self.boundary_weight, self.smoothing)
        if not all(np.isfinite(x) and x >= 0 for x in weights):
            raise ValueError("Retiming weights and smoothing must be nonnegative and finite")


class RetimingError(RuntimeError):
    """No timing candidate meets the emitted-motion limits/validation requirements."""


@dataclass(frozen=True)
class RetimedTrajectorySegment:
    positions: np.ndarray  # [T, robot_dof], in ROBOT order
    velocities: np.ndarray
    accelerations: np.ndarray
    times: np.ndarray  # local seconds from zero
    duration: float
    dt: float  # actual uniform timestep, close to requested output_dt
    style_cost: float  # unweighted emitted motion score against the selected target
    boundary_cost: float  # unweighted squared speed-target errors
    objective: float  # ranking score, equal to style_cost
    original_style_cost: float
    target_latent: np.ndarray
    path_positions: np.ndarray  # geometry sampled at the clock knots
    path_progress: np.ndarray
    clock: np.ndarray  # normalized arrival times at uniformly spaced arc-fraction knots
    lead_speed: float
    trail_speed: float


def clock_knots(theta: jax.Array, rail: float = 1.0) -> jax.Array:
    """Positive interval time shares -> monotone normalized arrival times [B,K]."""
    shares = jax.nn.softmax(rail * jnp.tanh(theta), axis=-1)
    return jnp.pad(jnp.cumsum(shares, axis=-1), ((0, 0), (1, 0)))


def _sample(path, tau, fractions):
    """Interpolate adjacent arc knots directly at their learned arrival times."""
    index = (fractions[..., None] >= tau[:, None, :-1]).sum(-1) - 1
    index = jnp.clip(index, 0, tau.shape[-1] - 2)
    left = jnp.take_along_axis(tau, index, axis=1)
    right = jnp.take_along_axis(tau, index + 1, axis=1)
    u = (fractions - left) / jnp.maximum(right - left, 1e-9)
    # Match torch.clamp's unit derivative exactly at both bounds.
    u = jnp.where(u < 0, 0, jnp.where(u > 1, 1, u))
    return path[index] + u[..., None] * (path[index + 1] - path[index])


def timing_objective(
    encoder: MotionEncoder,
    path: jax.Array,
    theta: jax.Array,
    span: jax.Array,
    target: jax.Array,
    *,
    joint_indices: tuple[int, ...],
    n_frames: int,
    lead_speed: float,
    trail_speed: float,
    config: RetimeConfig,
) -> tuple[jax.Array, jax.Array]:
    """Per-start (style, boundary) costs on a FIXED model-rate grid.

    span is duration in model-rate frame intervals, not a sample count rounded to
    an integer. A soft prefix mask makes its effect differentiable. The encoder's
    temporal filters keep their trained physical timescale throughout optimization.
    """
    frames = jnp.arange(n_frames, dtype=path.dtype)
    tau = clock_knots(theta, config.profile_rail)
    mapped = path[:, jnp.asarray(joint_indices)]
    q = _sample(mapped, tau, frames[None] / span[:, None])
    mask = span[:, None, None] - frames[None, None]
    mask = jnp.where(mask < 0, 0, jnp.where(mask > 1, 1, mask))
    features = encoder.features_at_model_rate(q) * mask
    latent, _ = encoder.encode(features, mask, padding_exact=True)
    dz = latent - target
    style = jnp.sum((dz @ encoder.precision_cholesky) ** 2, axis=-1)
    boundary = jnp.zeros_like(style)
    endpoint_frames = jnp.stack((jnp.zeros_like(span), jnp.ones_like(span), span - 1, span), -1)
    endpoint_q = _sample(mapped, tau, endpoint_frames / span[:, None])
    for a, b, speed in ((0, 1, lead_speed), (2, 3, trail_speed)):
        if speed > 0:
            # A clamped norm has a finite gradient even for a stationary path.
            norm = jnp.sqrt(
                jnp.maximum(jnp.sum((endpoint_q[:, b] - endpoint_q[:, a]) ** 2, -1), 1e-16)
            )
            boundary = boundary + (norm * encoder.spec.sample_rate_hz - speed) ** 2
    return style, boundary


class _Candidates(NamedTuple):
    theta: jax.Array
    span: jax.Array
    finite: jax.Array


@partial(
    jax.jit, static_argnames=("joint_indices", "n_frames", "lead_speed", "trail_speed", "config")
)
def _optimize(
    encoder,
    path,
    spans,
    lower_span,
    upper_span,
    target,
    *,
    joint_indices,
    n_frames,
    lead_speed,
    trail_speed,
    config,
):
    def objective(params):
        style, boundary = timing_objective(
            encoder,
            path,
            params["theta"],
            params["span"],
            target,
            joint_indices=joint_indices,
            n_frames=n_frames,
            lead_speed=lead_speed,
            trail_speed=trail_speed,
            config=config,
        )
        return style + config.boundary_weight * boundary

    initial = {"theta": jnp.zeros((len(spans), config.knots - 1), dtype=path.dtype), "span": spans}
    zero = jax.tree.map(jnp.zeros_like, initial)
    rates = {
        "theta": config.profile_learning_rate,
        "span": config.duration_learning_rate * (upper_span - lower_span),
    }

    def step(carry, i):
        params, m, v = carry
        grad = jax.grad(lambda p: objective(p).sum())(params)
        m = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, m, grad)
        v = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g * g, v, grad)
        count = i + 1
        params = jax.tree.map(
            lambda p, m, v, lr: (
                p - lr * (m / (1 - 0.9**count)) / (jnp.sqrt(v / (1 - 0.999**count)) + 1e-8)
            ),
            params,
            m,
            v,
            rates,
        )
        params["span"] = jnp.clip(params["span"], lower_span, upper_span)
        return (params, m, v), None

    (final, _, _), _ = jax.lax.scan(step, (initial, zero, zero), jnp.arange(config.iterations))
    finite = jnp.isfinite(final["theta"]).all(-1) & jnp.isfinite(final["span"])
    return _Candidates(final["theta"], final["span"], finite)


def _prepare_geometry(q: np.ndarray, config: RetimeConfig) -> np.ndarray:
    """Fit the upstream chord-length spline once and pin the two exact endpoints."""
    from scipy.interpolate import CubicSpline, make_smoothing_spline

    keep = [0]
    for i in range(1, len(q) - 1):
        if np.linalg.norm(q[i] - q[keep[-1]]) > 1e-4:
            keep.append(i)
    while len(keep) > 1 and np.linalg.norm(q[-1] - q[keep[-1]]) <= 1e-4:
        keep.pop()
    if len(keep) < 2:
        raise RetimingError("Encoder retiming needs at least three distinct waypoints")
    points = q[[*keep, -1]]
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    grid = np.linspace(0.0, distance[-1], config.knots)
    knots = None
    if len(points) >= 6:
        try:
            knots = np.stack(
                [
                    make_smoothing_spline(distance, column, lam=config.smoothing)(grid)
                    for column in points.T
                ],
                axis=1,
            )
        except (ValueError, np.linalg.LinAlgError):
            pass  # TiPToP falls back to a natural cubic on an ill-conditioned fit.
    if knots is None:
        knots = CubicSpline(distance, points, bc_type="natural")(grid)
    knots[[0, -1]] = q[[0, -1]]
    return knots


def _limits(limits, dof, name):
    values = np.asarray(limits, dtype=np.float64)
    if values.shape != (dof,) or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError(f"{name} must contain one positive finite value per robot joint")
    return values


def _score_emitted(encoder, positions, times, mapping, target):
    count = max(6, int(round(times[-1] * encoder.spec.sample_rate_hz)) + 1)
    grid = np.linspace(0.0, times[-1], count)
    q = np.stack([np.interp(grid, times, positions[:, j]) for j in mapping.indices], -1)
    # Different durations give different lengths. Differentiate the unpadded
    # samples before padding to avoid compiling an encoder for every length.
    channels = [q.astype(np.float32)]
    for _ in range(3):
        channels.append(np.gradient(channels[-1], 1 / encoder.spec.sample_rate_hz, axis=0))
    features = np.concatenate(channels, axis=1)
    padded = np.pad(features, ((0, -count % 64), (0, 0)))
    return float(_score_window(encoder, jnp.asarray(padded), count, target))


@jax.jit
def _score_window(encoder, channels, count, target):
    mask = (jnp.arange(len(channels)) < count)[None, None, :].astype(channels.dtype)
    x = ((channels - encoder.chan_mu) / encoder.chan_sd).T[None]
    z, _ = encoder.encode(x * mask, mask, padding_exact=True)
    residual = (z[0] - target) @ encoder.precision_cholesky
    return jnp.sum(residual**2)


def _boundary_cost(positions, times, mapping, lead_speed, trail_speed, rate):
    points = np.array([0.0, min(1 / rate, times[-1]), max(0.0, times[-1] - 1 / rate), times[-1]])
    q = np.stack([np.interp(points, times, positions[:, j]) for j in mapping.indices], -1)
    result = 0.0
    for a, b, speed in ((0, 1, lead_speed), (2, 3, trail_speed)):
        if speed > 0:
            result += (np.linalg.norm(q[b] - q[a]) * rate - speed) ** 2
    return float(result)


def retime_trajectory_segment(
    encoder: MotionEncoder,
    positions,
    *,
    joint_map: JointMap,
    original_duration: float,
    output_dt: float,
    velocity_limits,
    acceleration_limits,
    lead_speed: float = 0.0,
    trail_speed: float = 0.0,
    config: RetimeConfig = RetimeConfig(),
    duration_bounds: tuple[float, float] | None = None,
    source_times=None,
    target_latent=None,
    key: jax.Array | None = None,
    trajectory_validator: Callable[[np.ndarray, np.ndarray], bool] | None = None,
) -> RetimedTrajectorySegment:
    """Optimize only a trajectory segment's clock, then select a limit-feasible emitted candidate.

    Default target is the reference mean. `target_latent` supplies a fixed target;
    alternatively `key` samples once from the reference Gaussian, shared by all
    starts and final ranking (no hidden/global RNG). Output is in robot joint order.

    `source_times`, if supplied, are local timestamps of the input path's original
    execution; otherwise input points are assumed uniformly spaced over original_duration.
    Positive lead/trail speeds are soft targets in model coordinates. Zero requests
    a pinned endpoint velocity after checking the emitted position derivatives.
    Smoothing changes geometry explicitly; validate collision/task feasibility with
    trajectory_validator. It receives the emitted positions and timestamps.
    """
    q = np.asarray(positions, dtype=np.float64)
    if q.ndim != 2 or len(q) < 2 or q.shape[-1] != len(joint_map.robot_joint_names):
        raise ValueError("Expected positions [time>=2,robot_joints] matching JointMap")
    if not np.isfinite(q).all():
        raise ValueError("Positions must be finite")
    if joint_map.model_joint_names != encoder.spec.joint_names:
        raise ValueError("JointMap does not match the encoder")
    if not all(np.isfinite(x) and x > 0 for x in (original_duration, output_dt)):
        raise ValueError("original_duration and output_dt must be positive and finite")
    if not all(np.isfinite(x) and x >= 0 for x in (lead_speed, trail_speed)):
        raise ValueError("Boundary speeds must be nonnegative and finite")
    vel_cap = _limits(velocity_limits, q.shape[1], "velocity_limits")
    acc_cap = _limits(acceleration_limits, q.shape[1], "acceleration_limits")
    source_times = (
        np.linspace(0.0, original_duration, len(q))
        if source_times is None
        else np.asarray(source_times, dtype=np.float64)
    )
    if (
        source_times.shape != (len(q),)
        or not np.isfinite(source_times).all()
        or source_times[0] != 0
        or not np.isclose(source_times[-1], original_duration)
        or np.any(np.diff(source_times) <= 0)
    ):
        raise ValueError("source_times must increase from zero to original_duration")
    if duration_bounds is None:
        lower = max(config.min_duration, config.min_duration_multiplier * original_duration)
        upper = min(config.max_duration, config.max_duration_multiplier * original_duration)
        if upper <= lower:
            upper = 1.5 * lower
    else:
        lower, upper = duration_bounds
    if not np.isfinite([lower, upper]).all() or lower <= 0 or upper < lower:
        raise ValueError("Duration bounds must be positive, finite and ordered")
    if lower * encoder.spec.sample_rate_hz < 2:
        raise ValueError("Minimum duration must span at least two model-rate intervals")
    if target_latent is not None and key is not None:
        raise ValueError("Choose either target_latent or key, not both")
    target = encoder.latent_mean
    if key is not None:
        # P=C C.T -> covariance draw = C^{-T} epsilon.
        noise = jax.random.normal(key, encoder.latent_mean.shape)
        target = target + jnp.linalg.solve(encoder.precision_cholesky.T, noise)
    elif target_latent is not None:
        target = jnp.asarray(target_latent, dtype=jnp.float32)
    if target.shape != encoder.latent_mean.shape or not np.isfinite(target).all():
        raise ValueError("target_latent must be finite and match the latent dimension")

    path = _prepare_geometry(q, config)
    rate = encoder.spec.sample_rate_hz
    starts = np.geomspace(lower, upper, config.starts + 2)[1:-1] * rate
    candidates = _optimize(
        encoder,
        jnp.asarray(path, dtype=jnp.float32),
        jnp.asarray(starts, dtype=jnp.float32),
        jnp.float32(lower * rate),
        jnp.float32(upper * rate),
        target,
        joint_indices=joint_map.indices,
        n_frames=int(np.ceil(upper * rate)) + 8,
        lead_speed=lead_speed,
        trail_speed=trail_speed,
        config=config,
    )
    clocks = np.asarray(clock_knots(candidates.theta, config.profile_rail))
    durations = np.clip(np.asarray(candidates.span, dtype=np.float64) / rate, lower, upper)
    valid = np.asarray(candidates.finite)
    knots = path.astype(np.float32)
    best = None
    for duration, clock, finite in zip(durations, clocks, valid, strict=True):
        if not finite or not np.isfinite(duration) or not np.isfinite(clock).all():
            continue
        count = max(3, int(round(duration / output_dt)) + 1)
        times = np.linspace(0.0, duration, count)
        fractions = np.linspace(0.0, 1.0, count, dtype=np.float32)
        index = np.clip(np.searchsorted(clock[:-1], fractions, side="right") - 1, 0, len(clock) - 2)
        u = np.clip(
            (fractions - clock[index]) / np.maximum(clock[index + 1] - clock[index], 1e-9), 0, 1
        )
        emitted = (knots[index] + u[:, None] * (knots[index + 1] - knots[index])).astype(np.float64)
        emitted[0], emitted[-1] = q[0], q[-1]
        dt = float(times[1])
        velocities = np.gradient(emitted, dt, axis=0)
        accelerations = np.gradient(velocities, dt, axis=0)
        if (
            not np.isfinite(velocities).all()
            or not np.isfinite(accelerations).all()
            or np.any(np.abs(velocities) > vel_cap)
            or np.any(np.abs(accelerations) > acc_cap)
        ):
            continue
        if trajectory_validator is not None and not trajectory_validator(emitted, times):
            continue
        style = _score_emitted(encoder, emitted, times, joint_map, target)
        if np.isfinite(style) and (best is None or style < best[0]):
            best = (style, emitted, times, velocities, accelerations, clock)
    if best is None:
        raise RetimingError(
            "No emitted trajectory segment satisfies motion limits and trajectory validation "
            f"within duration bounds [{lower:.3g}, {upper:.3g}] seconds"
        )
    style, emitted, times, velocities, accelerations, clock = best
    if lead_speed == 0:
        velocities[0] = 0.0
    if trail_speed == 0:
        velocities[-1] = 0.0
    boundary = _boundary_cost(emitted, times, joint_map, lead_speed, trail_speed, rate)
    original_style = _score_emitted(encoder, q, source_times, joint_map, target)
    return RetimedTrajectorySegment(
        emitted,
        velocities,
        accelerations,
        times,
        float(times[-1]),
        float(times[1]),
        style,
        boundary,
        style,
        original_style,
        np.asarray(target),
        path,
        np.linspace(0.0, 1.0, len(path)),
        clock,
        lead_speed,
        trail_speed,
    )
