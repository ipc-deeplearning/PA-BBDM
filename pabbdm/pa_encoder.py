"""
Polarization-Aware Encoder for cross-attention conditioning.

Projects 16-channel Mueller matrix data to a context tensor consumed by
the UNet's SpatialTransformer cross-attention layers at each denoising step.

Unlike the full V2 model, this encoder does NOT use ChannelSelfAttention —
the raw Mueller features are directly projected via a 1×1 convolution.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PolarizationEncoder(nn.Module):
    """Minimal encoder: 16ch → context_dim, pooled to target_res."""

    def __init__(self, in_channels=16, context_dim=512, target_res=32, normalize_input=True):
        super().__init__()
        self.target_res = target_res
        # Only the attention branch is standardized. The separate raw MM
        # concatenation/bridge path retains absolute channel values.
        self.input_norm = (nn.GroupNorm(in_channels, in_channels, eps=1e-5, affine=False)
                           if normalize_input else nn.Identity())
        self.to_context = nn.Conv2d(in_channels, context_dim, kernel_size=1)

    def forward(self, x_cond):
        if x_cond.ndim != 4 or x_cond.shape[1] != self.to_context.in_channels:
            raise ValueError(f"Expected BCHW with {self.to_context.in_channels} MM channels; got {tuple(x_cond.shape)}")
        # Average pooling commutes with the 1x1 affine projection. Pool first
        # to avoid materializing 512 feature channels at full 256x256 resolution.
        if x_cond.shape[-2:] != (self.target_res, self.target_res):
            x_cond = F.adaptive_avg_pool2d(x_cond, (self.target_res, self.target_res))
        ctx = self.to_context(self.input_norm(x_cond))
        return ctx  # (B, context_dim, target_res, target_res)
