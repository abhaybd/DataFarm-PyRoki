"""Fetch the pinned ABC Sim and LIBERO benchmark objects, outside Git."""

import hashlib
import json
import tarfile
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

LIBERO = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
FILES = json.loads(Path(__file__).with_name("libero_objects.json").read_text())
# abc_sim/models/assets_manifest.json at amazon-far/abc d0832d12651d1b260a652861a14648dc5f3660c7
PACKS = {
    "mug": "06fe8d31f4849443bcdbe6decc7151d77744f4877afd3ae6cd57b98f0d7c165d",
    "mug_tree": "988d5f6455fd24f44f046d3ee88dddb867025ea05b84bcb22ed7f168a39fd71b",
    "bowl": "5479b4585a490559becf413bfba5c17618ffeecf954e61dbf62b381a8e47f592",
}
VERSION = hashlib.sha256(json.dumps([LIBERO, FILES, PACKS]).encode()).hexdigest()[:16]


def download(url):
    request = urllib.request.Request(url, headers={"User-Agent": "DataFarm-PyRoki-example"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


@lru_cache
def objects(cache):
    """Publish a complete, verified cache atomically for concurrent workers."""
    root = cache / f"objects-{VERSION}"
    if root.is_dir():
        return root
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        stage = Path(tmp) / "objects"
        stage.mkdir()

        def fetch(name):
            if name in PACKS:
                data = download(f"https://abc-data.timehorizons.org/sim_assets/{name}.tar.gz")
                if hashlib.sha256(data).hexdigest() != PACKS[name]:
                    raise ValueError(f"ABC Sim checksum mismatch: {name}")
                archive = Path(tmp) / f"{name}.tar.gz"
                archive.write_bytes(data)
                with tarfile.open(archive) as pack:
                    pack.extractall(stage, filter="data")
            else:
                base = f"https://raw.githubusercontent.com/Lifelong-Robot-Learning/LIBERO/{LIBERO}"
                data = download(f"{base}/libero/libero/assets/articulated_objects/{name}")
                if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != FILES[name]:
                    raise ValueError(f"LIBERO checksum mismatch: {name}")
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(fetch, [*PACKS, *FILES]))
        try:
            stage.rename(root)
        except OSError:
            if not root.is_dir():
                raise
    return root


if __name__ == "__main__":
    print(objects(Path("work/assets")))
