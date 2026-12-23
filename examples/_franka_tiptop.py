"""Run the pinned TiPToP encoder retimer using the converted Franka checkpoint."""

import hashlib
from functools import cache
from pathlib import Path

import numpy as np

from datafarm_pyroki import GripperEvent, RetimingError, interpolate_plan
from datafarm_pyroki.assets import resolve_model_asset

REVISION = "013c27a48389db70208f9edb696d137dd5137f02"
SOURCES = {
    "encoder_retiming": "60663f729da2dd27aea1dd10a3a88797c12ff648c4bbc3c7cabd7e0299ff556c",
    "trajectory_blending": "54f47d8246737bee62f1d544fabadb830015f5c6a64447d511cdb65afb084dd9",
}


@cache
def upstream():
    """Supply only the CPU scorer that would otherwise require cuRobo."""
    import torch
    from reference.torch_encoder import TrajectoryEncoder
    from reference.torch_runtime import torch_masked_encode
    from tiptop import encoder_retiming, trajectory_blending

    for module in (encoder_retiming, trajectory_blending):
        path = Path(module.__file__)
        if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCES[path.stem]:
            raise ValueError(f"Expected TiPToP {REVISION} for {path}")

    class Encoder(TrajectoryEncoder):
        def encode_mu_masked(self, x, mask):
            return torch_masked_encode(self, x, mask)[0]

        def encode_mu(self, x, mask):
            return self.encode(x, mask)[0]

    class Scorer(encoder_retiming._Scorer):
        def __init__(self):
            self.device = torch.device("cpu")
            self.n_joints = 7
            model = Encoder(28, 16, 113).eval().requires_grad_(False)
            with np.load(resolve_model_asset("droid_encoder.npz")) as f:
                model.load_state_dict(
                    {
                        key.removeprefix("state_dict/"): torch.tensor(f[key])
                        for key in f.files
                        if key.startswith("state_dict/")
                    }
                )
                self.pack = dict(
                    model=model,
                    chan_mu=torch.tensor(f["chan_mu"]),
                    chan_sd=torch.tensor(f["chan_sd"]),
                    droid_mean=torch.tensor(f["reference_mean"]),
                    droid_prec=torch.tensor(f["reference_precision"]),
                )

        def features(self, q):
            # Same one-sided endpoints and centered interior as cuRobo's _grad_time.
            channels = [q]
            for _ in range(3):
                channels.append(torch.gradient(channels[-1], spacing=1 / 15, dim=1)[0])
            x = torch.cat(channels, -1)
            return ((x - self.pack["chan_mu"]) / self.pack["chan_sd"]).transpose(1, 2).contiguous()

    torch.set_num_threads(1)
    encoder_retiming._SCORER = Scorer()
    return encoder_retiming


def timeline(steps):
    """Hold input geometry, gripper events, output rate and cap vectors constant."""
    engine = upstream()
    segments = interpolate_plan(steps)
    events, records, positions, times = [], [], [], []
    elapsed = 0.0
    for index, segment in enumerate(segments):
        if isinstance(segment, GripperEvent):
            events.append(dict(time=elapsed, command=segment.command))
            elapsed += segment.dwell_seconds
            positions.append(positions[-1][-1:])
            times.append(np.array([elapsed]))
            continue
        lead = 0.07 if index else 0.0
        trail = 0.07 if index < len(segments) - 1 else 0.0
        source = segment.dt * (len(segment.positions) - 1)
        try:
            q, _, _, dt = engine.encoder_retime_group(
                segment.positions,
                0.02,
                source,
                np.full(7, 2.0),
                np.full(7, 20.0),
                smoothing=3e-4,
                lead_speed=lead,
                trail_speed=trail,
                max_duration_mult=2.0,
            )
        except RuntimeError as exc:
            # An unretimed fallback would invalidate this comparison.
            if "found no duration" not in str(exc):
                raise
            raise RetimingError(str(exc)) from exc
        duration = dt * (len(q) - 1)
        # Match the common simulator adapter and pin shared event locations exactly.
        q[0], q[-1] = segment.positions[[0, -1]]
        start = int(bool(positions))
        positions.append(q[start:])
        times.append(elapsed + np.linspace(0, duration, len(q))[start:])
        elapsed += duration
        records.append(
            dict(
                revision=REVISION,
                duration=duration,
                source=source,
                lead_speed=lead,
                trail_speed=trail,
                smoothing=3e-4,
            )
        )
    return np.concatenate(positions), np.concatenate(times), events, records, 0.0
