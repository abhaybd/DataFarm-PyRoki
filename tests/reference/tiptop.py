"""Run the pinned TiPToP encoder retimer using the converted Franka checkpoint."""

import hashlib
from functools import cache
from pathlib import Path

import numpy as np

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
