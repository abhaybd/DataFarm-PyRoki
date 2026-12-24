import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from datafarm_pyroki import JointMap, RetimeConfig, RetimingError, retime_trajectory_segment
from datafarm_pyroki.retiming import (
    _prepare_geometry,
    _sample,
    clock_knots,
    timing_objective,
)


@pytest.fixture
def trajectory_segment_input(encoder):
    t = np.linspace(0.0, 1.0, 16)[:, None]
    q = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8]) + 0.07 * np.sin(t * np.arange(1, 8)[None])
    mapping = JointMap.from_names(encoder.spec.joint_names, encoder.spec.joint_names)
    return q, mapping


@pytest.fixture
def short_config():
    return RetimeConfig(starts=2, iterations=8, knots=8)


def test_tiptop_defaults_and_linear_clock():
    config = RetimeConfig()
    assert (config.knots, config.starts, config.iterations) == (64, 16, 500)
    assert (config.profile_learning_rate, config.duration_learning_rate) == (0.08, 0.0375)
    assert (config.min_duration_multiplier, config.max_duration_multiplier) == (0.2, 2.0)
    assert config.smoothing == 0.0003 and config.boundary_weight == 50.0
    tau = clock_knots(jnp.array([[0.2, -0.3, 0.6]]))
    assert np.all(np.diff(tau) > 0)
    np.testing.assert_allclose(tau[:, [0, -1]], [[0.0, 1.0]], atol=2e-7)
    path = jnp.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [2.0, 1.0]])
    midpoints = (tau[:, 1:] + tau[:, :-1]) / 2
    np.testing.assert_allclose(
        _sample(path, tau, midpoints)[0], (path[1:] + path[:-1]) / 2, atol=2e-7
    )


def test_arc_knots_keep_exact_ends_and_drop_near_duplicates(trajectory_segment_input):
    q, _ = trajectory_segment_input
    padded = np.vstack([q[0], q[0] + 1e-6, q[1:-1], q[-1] + 1e-6, q[-1]])
    path = _prepare_geometry(padded, RetimeConfig())
    np.testing.assert_array_equal(path, _prepare_geometry(q, RetimeConfig()))
    np.testing.assert_array_equal(path[[0, -1]], q[[0, -1]])
    assert path.shape == (64, 7)
    with pytest.raises(RetimingError, match="three distinct"):
        _prepare_geometry(q[:2], RetimeConfig())


def test_timing_cost_and_duration_profile_gradients_match_torch(encoder, torch_encoder):
    from reference.torch_runtime import torch_masked_encode

    with jax.enable_x64(True):
        precise = jax.tree.map(lambda x: x.astype(jnp.float64), encoder)
        model = copy.deepcopy(torch_encoder).double()
        rng = np.random.default_rng(8)
        path = rng.normal(size=(8, 7)) * 0.04
        theta = rng.normal(size=(2, 7)) * 0.1
        span = np.array([24.3, 31.7])
        config = RetimeConfig(knots=8, starts=2, iterations=2)
        tp = torch.tensor(path)
        tt = torch.tensor(theta, requires_grad=True)
        ts = torch.tensor(span, requires_grad=True)
        tau = torch.cat((torch.zeros(2, 1), torch.softmax(torch.tanh(tt), -1).cumsum(-1)), -1)

        def torch_sample(fractions):
            index = torch.searchsorted(tau.contiguous(), fractions.contiguous(), right=True) - 1
            index = index.clamp(0, tau.shape[-1] - 2)
            left = tau.gather(1, index)
            right = tau.gather(1, index + 1)
            u = ((fractions - left) / (right - left)).clamp(0, 1)
            return tp[index] + u[..., None] * (tp[index + 1] - tp[index])

        frames = torch.arange(48, dtype=torch.float64)
        q = torch_sample(frames[None] / ts[:, None])
        mask = (ts[:, None, None] - frames[None, None]).clamp(0, 1)

        def diff(x):
            return torch.cat(
                (
                    (x[:, 1:2] - x[:, :1]) * 15,
                    (x[:, 2:] - x[:, :-2]) * 7.5,
                    (x[:, -1:] - x[:, -2:-1]) * 15,
                ),
                dim=1,
            )

        v = diff(q)
        a = diff(v)
        features = torch.cat((q, v, a, diff(a)), -1)
        features = (
            (features - torch.tensor(np.asarray(precise.chan_mu)))
            / torch.tensor(np.asarray(precise.chan_sd))
        ).transpose(1, 2) * mask
        z, _ = torch_masked_encode(model, features, mask)
        dz = z - torch.tensor(np.asarray(precise.latent_mean))
        style = ((dz @ torch.tensor(np.asarray(precise.precision_cholesky))) ** 2).sum(-1)
        edge = torch_sample(
            torch.stack((torch.zeros_like(ts), torch.ones_like(ts), ts - 1, ts), -1) / ts[:, None]
        )
        boundary = ((edge[:, 1] - edge[:, 0]).norm(dim=-1) * 15 - 0.07) ** 2
        boundary += ((edge[:, 3] - edge[:, 2]).norm(dim=-1) * 15 - 0.08) ** 2
        loss = (style + 50 * boundary).sum()
        loss.backward()

        def objective(theta, span):
            style, bnd = timing_objective(
                precise,
                jnp.asarray(path),
                theta,
                span,
                precise.latent_mean,
                joint_indices=tuple(range(7)),
                n_frames=48,
                lead_speed=0.07,
                trail_speed=0.08,
                config=config,
            )
            return (style + 50 * bnd).sum()

        value, (grad_theta, grad_span) = jax.value_and_grad(objective, argnums=(0, 1))(
            jnp.asarray(theta), jnp.asarray(span)
        )
        np.testing.assert_allclose(value, loss.detach().numpy(), rtol=1e-8)
        np.testing.assert_allclose(grad_theta, tt.grad.numpy(), rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(grad_span, ts.grad.numpy(), rtol=1e-6, atol=1e-7)
        assert np.linalg.norm(grad_theta) > 0 and np.linalg.norm(grad_span) > 0


def test_actual_retimer_emits_feasible_motion(encoder, trajectory_segment_input, short_config):
    q, mapping = trajectory_segment_input
    result = retime_trajectory_segment(
        encoder,
        q,
        joint_map=mapping,
        original_duration=2.0,
        output_dt=0.02,
        velocity_limits=np.full(7, 3.0),
        acceleration_limits=np.full(7, 30.0),
        config=short_config,
        duration_bounds=(1.0, 3.0),
    )
    np.testing.assert_array_equal(result.positions[[0, -1]], q[[0, -1]])
    np.testing.assert_array_equal(result.path_positions, _prepare_geometry(q, short_config))
    np.testing.assert_allclose(result.velocities[[0, -1]], 0)
    np.testing.assert_allclose(
        result.accelerations,
        np.gradient(np.gradient(result.positions, result.dt, axis=0), result.dt, axis=0),
    )
    assert 1.0 <= result.duration <= 3.0 and np.all(np.diff(result.times) > 0)
    assert np.max(abs(result.velocities)) <= 3 and np.max(abs(result.accelerations)) <= 30
    assert np.isfinite(result.objective)
    assert result.objective == result.style_cost
    # Clock shape and scale are separate optimized quantities.
    assert result.clock.shape == (8,) and np.all(np.diff(result.clock) > 0)
    assert np.isclose(result.times[-1], result.duration)


def test_retimer_rejects_caps_and_failed_validation(
    encoder, trajectory_segment_input, short_config
):
    q, mapping = trajectory_segment_input
    kwargs = dict(
        joint_map=mapping,
        original_duration=2.0,
        output_dt=0.02,
        config=short_config,
        duration_bounds=(1.0, 3.0),
    )
    with pytest.raises(RetimingError, match="No emitted trajectory segment"):
        retime_trajectory_segment(
            encoder, q, velocity_limits=np.full(7, 1e-8), acceleration_limits=np.ones(7), **kwargs
        )
    with pytest.raises(RetimingError, match="No emitted trajectory segment"):
        retime_trajectory_segment(
            encoder,
            q,
            velocity_limits=np.full(7, 3.0),
            acceleration_limits=np.full(7, 30.0),
            trajectory_validator=lambda q, times: False,
            **kwargs,
        )
    with pytest.raises(ValueError, match="positive finite"):
        retime_trajectory_segment(
            encoder, q, velocity_limits=np.zeros(7), acceleration_limits=np.full(7, 30.0), **kwargs
        )


def test_explicit_target_and_random_key_are_reproducible(encoder, trajectory_segment_input):
    q, mapping = trajectory_segment_input
    kwargs = dict(
        joint_map=mapping,
        original_duration=2.0,
        output_dt=0.04,
        velocity_limits=np.full(7, 10.0),
        acceleration_limits=np.full(7, 1000.0),
        config=RetimeConfig(starts=1, iterations=2, knots=8),
        duration_bounds=(2.0, 2.0),
    )
    key = jax.random.key(3)
    a = retime_trajectory_segment(encoder, q, key=key, **kwargs)
    b = retime_trajectory_segment(encoder, q, key=key, **kwargs)
    np.testing.assert_array_equal(a.target_latent, b.target_latent)
    np.testing.assert_array_equal(a.positions, b.positions)
    expected = encoder.latent_mean + jnp.linalg.solve(
        encoder.precision_cholesky.T, jax.random.normal(key, encoder.latent_mean.shape)
    )
    np.testing.assert_allclose(a.target_latent, expected)
    with pytest.raises(ValueError, match="not both"):
        retime_trajectory_segment(encoder, q, key=key, target_latent=encoder.latent_mean, **kwargs)


def test_retimer_supports_other_joint_counts_and_checks_every_robot_joint(encoder):
    from dataclasses import replace

    from datafarm_pyroki import EncoderSpec

    # Synthetic expanded weights exercise the interface only; no transfer-learning
    # claim is made. Existing seven-coordinate filters occupy the corresponding
    # channels of a twelve-coordinate model; extra channels have zero weights.
    channel_indices = np.concatenate([np.arange(7) + group * 12 for group in range(4)])
    state = dict(encoder.state_dict)
    for name in [f"fb.{i}.weight" for i in range(6)] + ["t.0.weight"]:
        old = state[name]
        state[name] = jnp.zeros((old.shape[0], 48, old.shape[2])).at[:, channel_indices].set(old)
    mu = jnp.zeros(48).at[channel_indices].set(encoder.chan_mu)
    sd = jnp.ones(48).at[channel_indices].set(encoder.chan_sd)
    names = tuple(f"axis{i}" for i in range(12))
    custom = replace(
        encoder,
        state_dict=state,
        chan_mu=mu,
        chan_sd=sd,
        spec=EncoderSpec("shape-test-12", names, 15.0),
    )
    mapping = JointMap.from_names(tuple(reversed(names)), names)
    t = np.linspace(0.0, 1.0, 16)[:, None]
    q = 0.02 * np.sin(t * np.arange(1, 13)[None])
    robot_q = q[:, ::-1].copy()
    kwargs = dict(
        joint_map=mapping,
        original_duration=2.0,
        output_dt=0.04,
        acceleration_limits=np.full(12, 1000.0),
        config=RetimeConfig(starts=1, iterations=2, knots=8),
        duration_bounds=(1.0, 3.0),
    )
    result = retime_trajectory_segment(custom, robot_q, velocity_limits=np.full(12, 10.0), **kwargs)
    assert result.positions.shape[1] == 12
    np.testing.assert_array_equal(result.positions[[0, -1]], robot_q[[0, -1]])
    caps = np.full(12, 10.0)
    caps[0] = 1e-10  # coordinate outside the original seven still must obey its cap
    with pytest.raises(RetimingError):
        retime_trajectory_segment(custom, robot_q, velocity_limits=caps, **kwargs)


def test_pinned_tiptop_parity(encoder, trajectory_segment_input, monkeypatch):
    """Optional cross-framework check with the exact TiPToP modules (see docs/retiming.md)."""
    pytest.importorskip("tiptop.encoder_retiming")
    from reference.tiptop import upstream

    engine = upstream()
    q, mapping = trajectory_segment_input
    cfg = RetimeConfig(starts=2, iterations=2)
    monkeypatch.setattr(engine, "_N_STARTS", cfg.starts)
    monkeypatch.setattr(engine, "_ITERS", cfg.iterations)
    caps = np.full(7, 10.0), np.full(7, 1000.0)
    expected, _, _, dt = engine.encoder_retime_group(
        q,
        0.02,
        2.0,
        *caps,
        smoothing=3e-4,
        lead_speed=0.0,
        trail_speed=0.07,
        max_duration_mult=2.0,
    )
    actual = retime_trajectory_segment(
        encoder,
        q,
        joint_map=mapping,
        original_duration=2.0,
        output_dt=0.02,
        velocity_limits=caps[0],
        acceleration_limits=caps[1],
        trail_speed=0.07,
        config=cfg,
    )
    np.testing.assert_allclose(actual.positions, expected, atol=2e-5)
    np.testing.assert_allclose(actual.dt, dt, atol=1e-6)
    score = engine._SCORER.score_emitted(actual.positions, actual.duration)
    np.testing.assert_allclose(actual.style_cost, score, rtol=2e-5)


def test_only_final_candidates_ranked_by_emitted_style(
    monkeypatch, encoder, trajectory_segment_input, short_config
):
    from datafarm_pyroki import retiming

    q, mapping = trajectory_segment_input
    scored = []

    def score(encoder, path, times, mapping, target):
        scored.append(times[-1])
        return 1.0 / times[-1]

    monkeypatch.setattr(retiming, "_score_emitted", score)
    # A large diagnostic boundary cost must not change the winning clock.
    monkeypatch.setattr(retiming, "_boundary_cost", lambda q, t, *_: 1000 * t[-1])
    result = retime_trajectory_segment(
        encoder,
        q,
        joint_map=mapping,
        original_duration=2.0,
        output_dt=0.02,
        velocity_limits=np.full(7, 10.0),
        acceleration_limits=np.full(7, 1000.0),
        config=short_config,
        duration_bounds=(1.0, 3.0),
    )
    assert len(scored) == short_config.starts + 1  # final iterates and one source diagnostic
    assert scored[-1] == 2.0 and scored[0] != scored[1]
    assert result.duration == max(scored[:-1])
    assert result.objective == result.style_cost < result.boundary_cost
