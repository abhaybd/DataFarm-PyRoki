from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def examples(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.syspath_prepend(str(root / "franka_fast"))


def candidates(index, scale=0.02):
    return [
        dict(
            task="block",
            index=index,
            seed=index,
            candidate=j,
            token=5 + scale * j + 0.001 * index,
            unpad_token=5.1 + scale * j + 0.001 * index,
            motion=abs(j - 8),
            robust=1.0 if j >= 15 else 0.0,
        )
        for j in range(20)
    ]


def test_selection_is_paired_and_order_invariant():
    from selection import choose

    rows = candidates(7)
    chosen = choose(rows)
    assert chosen == choose(rows[::-1])
    assert chosen["low"]["candidate"] == 0
    assert chosen["high"]["candidate"] == 19
    assert chosen["median"]["candidate"] in [9, 10]
    assert chosen["motion"]["candidate"] == 8
    assert chosen["robust"]["candidate"] == 15
    with pytest.raises(ValueError):
        choose(rows[:-1])
    rows[-1]["seed"] = 42
    with pytest.raises(ValueError):
        choose(rows)


def test_separation_requires_effect_size_and_unpadded_gap():
    from selection import check, select, separation

    for size in [0.001, 0.02]:
        chosen = select([r for i in range(50) for r in candidates(i, size)])
        if size == 0.001:
            with pytest.raises(ValueError):
                check(separation(chosen))
        else:
            check(separation(chosen))
            for r in chosen:
                r["unpad_token"] = 5 + r["index"] * 0.001
            with pytest.raises(ValueError):
                check(separation(chosen))


def test_common_noise_without_gripper_changes():
    from selection_data import noise

    np.testing.assert_array_equal(noise(1, 3, 100), noise(1, 3, 140)[:100])
    assert noise(1, 3, 100).shape == (100, 7)
    assert not np.array_equal(noise(1, 3, 100), noise(1, 2, 100))


def test_paired_policy_comparison_uses_100_scenes_per_task():
    from selection_report import describe

    records = [
        dict(
            step=3000,
            arm=arm,
            task=t,
            rig="left" if i % 2 else "right",
            seed=start + i,
            training_seed=s,
            completed=i < cutoff,
        )
        for t, start in (("block", 10000), ("bowl", 13000), ("tabletop", 14000))
        for arm, cutoff in (("high", 20), ("low", 60))
        for s in (42, 43)
        for i in range(100)
    ]
    _, rates, deltas = describe("block", records, partial=True)
    match = next(r for r in rates if r["arm"] == "low" and r["task"] == "pooled")
    assert match["scenes"] == 200 and match["rate"] == pytest.approx(0.6)
    match = next(
        r for r in deltas if r["arm"] == "low" and r["reference"] == "high" and r["task"] == "block"
    )
    assert match["delta"] == pytest.approx(0.4)
    with pytest.raises(ValueError):
        describe("block", records + [records[0]], partial=True)
