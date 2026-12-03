"""PA-BBDM and its two single-module ablations, following manuscript Fig. 2."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from bbdm_mm16 import BBDMMM16, get_model_config
from model.BrownianBridge.base.modules.attention import (
    CrossAttention, FeedForward, SpatialTransformer,
)


VARIANTS = ("csam", "bcam", "pa")


class ChannelSelfAttention(nn.Module):
    """Use the 16 MM channels as tokens and retain full-resolution values."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(64)
        self.query = nn.Linear(64, 32, bias=False)
        self.key = nn.Linear(64, 32, bias=False)
        self.output = nn.Conv2d(16, 16, kernel_size=1, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, mm):
        tokens = self.norm(F.adaptive_avg_pool2d(mm, 8).flatten(2))
        query, key = self.query(tokens), self.key(tokens)
        logits = (query @ key.transpose(-1, -2)) / math.sqrt(query.shape[-1])
        weights = logits.softmax(dim=-1, dtype=torch.float32)
        values = mm.flatten(2)
        mixed = (weights.to(values.dtype) @ values).reshape_as(mm)
        return mm + self.output(mixed)


class BottleneckCrossAttention(SpatialTransformer):
    """Keep the native self-attention, then add polarized K/V and an FFN."""

    def __init__(self, native_attention, channels, heads, head_dim):
        # SpatialTransformer ancestry selects the UNet's context-aware dispatch.
        nn.Module.__init__(self)
        self.native_attention = native_attention
        self.query_norm = nn.LayerNorm(channels)
        self.context_norm = nn.LayerNorm(channels)
        self.cross = CrossAttention(channels, channels, heads=heads, dim_head=head_dim)
        self.ff_norm = nn.LayerNorm(channels)
        self.ff = FeedForward(channels, glu=True)
        for projection in (self.cross.to_out[0], self.ff.net[-1]):
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)

    def forward(self, hidden, context=None):
        if context is None:
            raise ValueError("BCAM needs polarized context")
        hidden = self.native_attention(hidden)
        tokens = hidden.flatten(2).transpose(1, 2)
        polar_tokens = context.flatten(2).transpose(1, 2)
        tokens = tokens + self.cross(self.query_norm(tokens), self.context_norm(polar_tokens))
        tokens = tokens + self.ff(self.ff_norm(tokens))
        return tokens.transpose(1, 2).reshape_as(hidden)


class PaperPABBDM(BBDMMM16):
    def __init__(self, variant):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown PA-BBDM variant: {variant}")
        super().__init__(get_model_config())
        self.variant = variant
        # Construct CSAM without changing the BCAM initialization stream.
        with torch.random.fork_rng(devices=[]):
            self.csam = ChannelSelfAttention() if variant in ("csam", "pa") else nn.Identity()

        self.polar_encoder = None
        if variant in ("bcam", "pa"):
            unet = self.model_config.BB.params.UNetParams
            channels = unet.model_channels * unet.channel_mult[-1]
            self.polar_encoder = nn.Sequential(
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.SiLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
                nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GroupNorm(8, 128), nn.SiLU(),
                nn.Conv2d(128, channels, kernel_size=1),
            )
            middle = self.denoise_fn.middle_block
            middle[1] = BottleneckCrossAttention(
                middle[1], channels, unet.num_heads, unet.num_head_channels,
            )

    def conditions(self, mm):
        refined = self.csam(mm)
        context = self.polar_encoder(refined) if self.polar_encoder is not None else None
        return self.cond_proj(mm), refined, context

    def forward(self, x, y, context=None):
        endpoint, refined, polar_context = self.conditions(y)
        timestep = torch.randint(self.num_timesteps, (x.shape[0],), device=x.device)
        return self.p_losses(x, endpoint, refined, timestep, polar_context)

    @torch.no_grad()
    def p_sample_loop(self, y, clip_denoised=True, sample_mid_step=False):
        endpoint, refined, polar_context = self.conditions(y)
        image = endpoint
        for index in tqdm(range(len(self.steps)), desc=f"{self.variant} sampling"):
            image, _ = self.p_sample(
                image, endpoint, refined, polar_context, index, clip_denoised,
            )
        return image

