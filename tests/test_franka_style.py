from pathlib import Path

import numpy as np
import pytest

from datafarm_pyroki import load_joint_prior


@pytest.fixture
def style(monkeypatch):
    examples = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(examples))
    monkeypatch.syspath_prepend(str(examples / "franka_fast"))
    import style_rank

    return style_rank


def test_batched_windows_match_unpadded_models(style, encoder, joint_prior_checkpoint):
    prior = load_joint_prior(joint_prior_checkpoint)
    t = np.arange(95, dtype="f")[:, None]
    q = np.array([0.1, -0.5, 0.2, -2.1, 0.1, 1.6, 0.8], dtype="f") + 0.2 * np.sin(
        t / 10 + np.arange(7, dtype="f")
    )
    inputs = np.stack([q, q])
    inputs[0, 51:] = 123
    actual = style.scorer(encoder, prior)(inputs, np.array([51, 95]))
    for row, n in zip(actual, (51, 95), strict=True):
        expected = [float(encoder.cost(q[:n], 1 / 15)), float(prior.nll(q[:n]).mean())]
        np.testing.assert_allclose(row, expected, rtol=5e-5, atol=1e-5)


def test_shared_sampling(style):
    series = {"a": np.arange(157), "b": np.arange(214)}
    for a, b in zip(
        list(style.windows("block", 1, series))[::2],
        list(style.windows("block", 1, series))[1::2],
        strict=True,
    ):
        assert 50 <= len(a[-1]) == len(b[-1]) <= 95
        assert a[1] == b[1]
        fractions = [start / (len(series[m]) - len(q) + 1) for m, _, start, q in (a, b)]
        assert abs(fractions[0] - fractions[1]) < 0.02
    with pytest.raises(ValueError):
        list(style.windows("block", 2, {"a": np.arange(49)}))


def test_paired_scores_validate_seeds(style):
    values = {
        ("droid", "block", m): {i: np.full((12, 2), i + x) for i in range(4)}
        for m, x in [("original", 2), ("datafarm", 0)]
    }
    ranks = style.summarize(values)
    assert ranks[0]["method"] == "datafarm"
    assert ranks[1]["delta_lo95"] == ranks[1]["delta_hi95"] == 2
    values["droid", "block", "original"].pop(1)
    with pytest.raises(ValueError, match="Unpaired"):
        style.summarize(values)
