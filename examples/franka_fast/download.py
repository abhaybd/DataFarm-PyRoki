"""Stage the exact π0-FAST checkpoint and tokenizers before offline Slurm jobs."""

import argparse
import base64
import hashlib
import json
import shutil
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

FAST = "ec4d7aa71691cac0b8bed6942be45684db2110f4"
HASHES = {
    "processing_action_tokenizer.py": "6f021ca1f4c1b194ab6fa399d80baf3d642eadb17efb8f73301e4ac401522c20",  # noqa: E501
    "processor_config.json": "f40cfbb1020858fe1d48c0f946b0c1315a90d6e84aa82710036f24f4c167706a",
    "special_tokens_map.json": "ca3d163bab055381827226140568f3bef7eaac187cebd76878e0b63e9e442356",
    "tokenizer_config.json": "b4030e2a13a0dea22e99d54c086fb320c71e66ad034ac4eba4301a0a27d5e5cd",
    "tokenizer.json": "6507dd709287fd018882120c0071787f1f62bad9f180f1e8c5235bda1b71fa78",
}


def fetch(item):
    name, url, digest = item
    dest = Path("cache") / name
    dest.parent.mkdir(exist_ok=True, parents=True)

    def matches(path):
        with path.open("rb") as stream:
            kind = "sha256" if len(digest) == 64 else "md5"
            h = hashlib.file_digest(stream, kind)
        return (
            h.hexdigest() if kind == "sha256" else base64.b64encode(h.digest()).decode()
        ) == digest

    if dest.exists() and matches(dest):
        return
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / "part"
        with urllib.request.urlopen(url, timeout=180) as stream, path.open("wb") as out:
            shutil.copyfileobj(stream, out)
        if not matches(path):
            raise ValueError(f"Unexpected checksum for {name}")
        path.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--droid-probe", action="store_true")
    args = parser.parse_args()
    base = json.loads(Path(__file__).with_name("base.json").read_text())
    if args.droid_probe:
        base.update(json.loads(Path(__file__).with_name("droid_probe.json").read_text()))
    items = [
        (key, f"https://storage.googleapis.com/openpi-assets/{key}?generation={gen}", digest)
        for key, (gen, digest) in base.items()
    ]
    items.extend(
        (f"fast/{k}", f"https://huggingface.co/physical-intelligence/fast/resolve/{FAST}/{k}", v)
        for k, v in HASHES.items()
    )
    items.append(
        (
            "openpi/big_vision/paligemma_tokenizer.model",
            "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model",
            "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6",
        )
    )
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, items))
