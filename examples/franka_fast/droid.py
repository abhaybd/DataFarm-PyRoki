"""Find comparable DROID tasks, reading instructions before any large image fields.

DROID 1.0.1 uses uncompressed TFRecord Example messages. Seek past unneeded
length-delimited protobuf fields instead of decoding the entire video corpus.
"""

import argparse
import json
import re
import struct
from pathlib import Path

import numpy as np
from study import HORIZON, HZ

SOURCE = Path("../../shared/datasets/droid/1.0.1")
MATCH = {
    "block": r"(?=.*\b(?:block|cube)s?\b)(?=.*\b(?:place|put|move|stack)\b)",
    "bowl": r"(?=.*\b(?:into|in|inside)\b.*\bbowl\b)(?=.*\b(?:place|put|move|drop)\b)",
    "open_drawer": r"(?=.*\bopen\b)(?=.*\bdrawer\b)(?!.*\bclose\b)",
    "open_microwave": r"(?=.*\bopen\b)(?=.*\bmicrowave\b)(?!.*\bclose\b)",
    "mug": r"(?=.*\b(?:mug|cup)s?\b)(?=.*\b(?:hang|hook|rack|mug tree)\b)",
}
CAMS = ("exterior_image_1_left", "wrist_image_left")


def number(f):
    value = 0
    for pos in range(0, 70, 7):
        b = f.read(1)[0]
        value |= (b & 127) << pos
        if b < 128:
            return value
    raise ValueError("Invalid varint")


def field(f, tag=10):
    if number(f) != tag:
        raise ValueError("Unexpected DROID record schema")
    size = number(f)
    return f.tell() + size


def read_bytes(f):
    end = field(f)
    return f.read(end - f.tell())


def records(f):
    while header := f.read(12):
        length = struct.unpack("<QI", header)[0]
        end = f.tell() + length
        if field(f) != end:
            raise ValueError("Unexpected example length")
        offsets = {}
        while f.tell() < end:
            last = field(f)
            key = read_bytes(f).decode()
            offsets[key] = f.tell()
            f.seek(last)
        yield offsets
        f.seek(end + 4)


def text(f, offset):
    f.seek(offset)
    field(f, 18)
    field(f)
    return read_bytes(f).decode().strip().lower()


def floats(f, offset, width):
    f.seek(offset)
    field(f, 18)
    field(f, 18)
    return np.frombuffer(read_bytes(f), "<f4").reshape(-1, width)


def images(f, offset, indices):
    import cv2

    f.seek(offset)
    field(f, 18)
    field(f)
    result = []
    for i in range(max(indices) + 1):
        if i in indices:
            im = cv2.imdecode(np.frombuffer(read_bytes(f), np.uint8), cv2.IMREAD_COLOR)
            result.append(cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA)[:, :, ::-1])
        else:
            f.seek(field(f))
    return result


def scan(start, stop, out):
    rows = []
    for shard in range(start, stop):
        path = SOURCE / f"droid_101-train.tfrecord-{shard:05}-of-02048"
        with path.open("rb") as f:
            for record, offsets in enumerate(records(f)):
                prompt = text(f, offsets["steps/language_instruction"])
                if len(prompt) > 100:
                    continue
                for name, pattern in MATCH.items():
                    if re.match(pattern, prompt):
                        rows.append(
                            dict(
                                task=name, shard=shard, episode=record, prompt=prompt, keys=offsets
                            )
                        )
                        break
    out.write_text(json.dumps(rows))
    print(len(rows), flush=True)


def extract(rows, out, limit):
    out.mkdir(parents=True, exist_ok=True)
    for task in MATCH:
        count = 0
        for row in rows:
            if row["task"] != task:
                continue
            path = SOURCE / f"droid_101-train.tfrecord-{row['shard']:05}-of-02048"
            keys = row["keys"]
            with path.open("rb") as f:
                joints = floats(f, keys["steps/observation/joint_position"], 7)
                grip = floats(f, keys["steps/observation/gripper_position"], 1)
                cmd = floats(f, keys["steps/action_dict/gripper_position"], 1)
                if len(joints) < HORIZON + 16:
                    continue
                states = np.column_stack((joints, grip))
                actions = np.column_stack((np.diff(joints, axis=0) * HZ, cmd[:-1]))
                idx = np.linspace(0, len(actions) - HORIZON, 16, dtype=int)
                cams = [images(f, keys["steps/observation/" + cam], idx) for cam in CAMS]
            if not np.isfinite(actions).all() or not np.isfinite(states).all():
                continue
            np.savez(
                out / f"{task}-{count:03}.npz",
                prompt=row["prompt"],
                shard=row["shard"],
                episode=row["episode"],
                states=states[idx],
                actions=actions[idx[:, None] + np.arange(HORIZON)],
                images=np.array(cams),
            )
            count += 1
            if count >= limit:
                break
        print(task, count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("scan", "extract"))
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=128)
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--root", type=Path, default=Path("work/human"))
    args = p.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    if args.action == "scan":
        scan(args.start, args.stop, args.root / f"index-{args.start:04}.json")
    else:
        rows = [
            r
            for path in sorted(args.root.glob("index-*.json"))
            for r in json.loads(path.read_text())
        ]
        extract(rows, args.root / "episodes", args.limit)
