from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def examples(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.syspath_prepend(str(root / "franka_fast"))


def test_action_mask_excludes_prompt_and_terminal_tokens():
    from action_nll import action_mask

    ids = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 0])
    suffix = np.array([0, 0, 1, 1, 1, 1, 1, 1, 1, 0], bool)
    mask = action_mask(ids, suffix, [3, 4], [8, 9])
    assert np.flatnonzero(mask).tolist() == [4, 5, 6]
    with pytest.raises(ValueError):
        action_mask(ids, suffix, [2], [8, 9])
    suffix[6] = False
    with pytest.raises(ValueError):
        action_mask(ids, suffix, [3, 4], [8, 9])


def test_averages_by_training_window():
    from action_nll_report import episode

    group = [
        dict(
            steps=12,
            t=i,
            padded=str(i > 0),
            tokens=2 if i == 0 else 4,
            suffix_tokens=8,
            action_nll=4,
            sequence_nll=5,
            suffix_nll=6,
        )
        for i in range(0, 12, 3)
    ]
    row = episode(group)
    assert row["token"] == 1.25 and row["unpad_token"] == 2
    assert row["training_loss"] == 0.75 and row["chunk"] == 4 and row["sequence"] == 5
    with pytest.raises(ValueError):
        episode(group[1:])


def test_joint_wins_and_exact_ranking():
    from action_nll_report import assess

    x = np.arange(5)
    stats = assess(x, -x, np.array([4, 3, 1, 2, 1]))
    assert stats["source_rho"] == pytest.approx(1)
    assert stats["source_p"] == pytest.approx(2 / 120)
    assert stats["better_both"] == stats["correct"] == 8
    assert assess(-x, -x, np.array([4, 3, 1, 2, 1]))["correct"] == 0


def test_report_uses_existing_matched_outcomes():
    from action_nll import SETS
    from action_nll_report import METRICS, associations, evaluation_intervals, summary

    data = [
        dict(
            cohort=c,
            task=t,
            method=m,
            seed=i,
            rig=(i + (j == 1 and i == 0)) % 2,
            **dict.fromkeys(METRICS, j),
        )
        for j, (c, t, m) in enumerate(SETS)
        for i in range(50)
    ]
    rows = summary(data)
    assert len(rows) == 62
    assert {r["demos"] for r in rows if r["scope"] == "same_rig"} == {49}
    stats = associations(rows)
    assert len(stats) == 12 * len(METRICS)
    assert all(
        s["better_both"] == 5 for s in stats if s["jax_set"] == "original" and s["step"] == 3000
    )
    ci = evaluation_intervals(rows, draws=100)
    assert len(ci) == 8 * len(METRICS)
    assert all(r["delta_lo"] == r["delta_hi"] == 0 for r in ci)
    expected = {
        (r["step"], r["metric"]): r["transfer_rho"]
        for r in stats
        if r["scope"] == "all" and r["jax_set"] == "original"
    }
    for r in ci:
        if r["outcome"] == "pooled":
            assert r["rho"] == pytest.approx(expected[r["step"], r["metric"]])
