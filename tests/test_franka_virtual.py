from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def examples(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.syspath_prepend(str(root / "franka_fast"))


def test_replay_probe_excludes_optimizer_starts():
    from virtual_update import STEPS, probe_indices

    sizes = np.arange(55, 105)
    probes = list(probe_indices(sizes, 8))
    assert len(probes) == len(sizes)
    for size, ix in zip(sizes, probes, strict=True):
        assert len(ix) == 8 and 0 <= ix[0] < ix[-1] < size and np.all(np.diff(ix) > 0)
    for seed in [42, 43]:
        rng = np.random.default_rng(seed)
        for _ in range(STEPS[-1] * 8):
            index = rng.integers(len(sizes))
            assert rng.integers(sizes[index]) not in probes[index]
    with pytest.raises(ValueError):
        list(probe_indices([10], 8))


def test_replay_covers_all_existing_lora_baselines():
    from action_nll import SETS
    from action_nll_report import OUT, read
    from virtual_update import RUNS

    expected = {
        (r["cohort"], r["task"], r["method"], int(r["training_seed"]))
        for r in read(OUT / "results.csv")
    }
    assert len(RUNS) == len(expected) == 13
    assert {(*SETS[i], seed) for i, seed in RUNS} == expected


def test_paired_deltas_and_combined_ranks():
    from virtual_report import METRICS, changes, rank_costs

    assert changes({"A": 2, "B": 5}, {"B": 6, "A": 0}) == {"A": -2, "B": 1}
    with pytest.raises(ValueError):
        changes({"A": 1}, {"B": 1})
    rows = [
        {**dict.fromkeys(METRICS, 0), "toys": t, "synthetic": s}
        for t, s in [(0.1, -0.75), (0.2, -0.8), (-0.05, -1.0)]
    ]
    np.testing.assert_array_equal(rank_costs(rows)["combined"], [2.5, 2.5, 1])


def test_reference_changes_use_actual_projection_and_episode_weight():
    from virtual_report import measure

    baseline = {
        "synthetic": {str(i): 3.0 for i in range(50)},
        "toys": {str(i): 2.0 for i in range(31)},
        "droid": {
            f"{task}-{i}": 4.0
            for task in ("block", "bowl", "mug", "open_drawer", "open_microwave")
            for i in range(17 if task == "mug" else 20)
        },
    }
    after = {group: dict(values) for group, values in baseline.items()}
    after["droid"]["bowl-3"] -= 0.5
    result = dict(
        probes={"0": baseline, "50": after},
        updates={"1": {"toys": 0.1}, "50": dict(norm=0.4, synthetic=-0.1, toys=0.2, droid=-0.05)},
        norms={"synthetic": 1.2},
        cosine=dict(toys=0.7, droid=0.5),
    )
    stats = measure(result, 50)
    assert stats["droid"] == pytest.approx(-0.5 / 97)
    assert stats["droid_bowl"] == pytest.approx(-0.5 / 20)
    assert stats["neg_cosine_toys"] == -0.7
    assert stats["linear_toys"] == 0.2 and stats["toys"] == 0
    assert stats["synthetic_lo"] == stats["synthetic_hi"] == 0
