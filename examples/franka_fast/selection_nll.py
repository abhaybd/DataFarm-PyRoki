"""Score every DROID start in a five-scene shard of the matched candidate pool."""

import argparse
import json

from action_nll import file_windows, score_files
from selection_data import COUNT, ROOT, TASKS


def files(task, start, stop):
    for i in range(start, stop):
        folder = ROOT / task / str(i)
        rows = json.loads((folder / "manifest.json").read_text())
        if len(rows) != COUNT:
            raise ValueError("Missing candidates")
        for j, r in enumerate(rows):
            if (r["index"], r["task"], r["candidate"]) != (i, task, j):
                raise ValueError("Mismatched episode")
            yield i, r["seed"], folder / f"rgb-{j:02}.npz", dict(candidate=j)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shard", type=int, choices=range(20))
    shard = p.parse_args().shard
    task = TASKS[shard // 10]
    start = 5 * (shard % 10)
    score_files(
        ROOT / task / f"nll-{start:02}.csv",
        lambda codec: file_windows(files(task, start, start + 5), task, codec),
    )
