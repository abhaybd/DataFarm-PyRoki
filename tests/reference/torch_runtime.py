"""Prefix-masked inference shared by parity tests and the TiPToP adapter."""

import torch


def torch_masked_encode(model, x, mask):
    """Independent evaluation of the runtime's prefix-masked temporal branch."""
    from reference.torch_encoder import masked_mean_std

    pooled = []
    for conv, norm in zip(model.fb, model.fbn):
        pooled.extend(masked_mean_std(norm(conv(x)).abs(), mask))
    features = x
    for layer in model.t:
        features = layer(features)
        if isinstance(layer, torch.nn.Conv1d):
            mask = mask[:, :, :: layer.stride[0]][:, :, : features.shape[-1]]
        features = features * mask
    mean, std = masked_mean_std(features, mask)
    maximum = (features + ((mask > 0.5).to(features.dtype) - 1) * 1e9).amax(-1)
    return model.to_lat(model.fc(torch.cat([*pooled, mean, std, maximum], dim=1))).chunk(2, 1)
