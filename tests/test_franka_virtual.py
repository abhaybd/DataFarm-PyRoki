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
