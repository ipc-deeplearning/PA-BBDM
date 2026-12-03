"""Pixel-space BBDM adapted to MM16 -> HE, with native UNet self-attention."""
import hashlib
import json
from pathlib import Path
import torch
from torch import nn
from tqdm import tqdm
from pabbdm.pa_bbdm import PABBDM, get_model_config as pa_config
from model.BrownianBridge.base.modules.diffusionmodules.openaimodel import UNetModel, AttentionBlock


def get_model_config():
    cfg=pa_config()
    cfg.BB.params.normalize_polar_context=False
    cfg.BB.params.UNetParams.use_spatial_transformer=False
    cfg.BB.params.UNetParams.context_dim=None
    return cfg


class BBDMMM16(PABBDM):
    """Shares bridge schedule/objective/sampler; excludes PA encoder and cross-attention."""
    def __init__(self,model_config):
        nn.Module.__init__(self)
        self.model_config=model_config
        mp=model_config.BB.params
        for key in ['num_timesteps','mt_type','max_var','eta','skip_sample','sample_type','sample_step','loss_type','objective']:
            setattr(self,key,getattr(mp,key))
        self.steps=None;self.register_schedule()
        self.image_size=mp.UNetParams.image_size
        self.channels=mp.UNetParams.in_channels
        self.condition_key=mp.UNetParams.condition_key
        self.denoise_fn=UNetModel(**vars(mp.UNetParams))
        self.out_channels=mp.UNetParams.out_channels
        self.cond_proj=nn.Conv2d(self.channels-self.out_channels,self.out_channels,1)
        # The legacy AttentionBlock always forces custom reentrant checkpointing,
        # which does not preserve autocast. Bypass it when use_checkpoint=False.
        # This changes memory/recomputation only; native QKV attention is retained.
        for module in self.denoise_fn.modules():
            if isinstance(module,AttentionBlock):
                assert not module.use_checkpoint
                module.forward=module._forward
        assert not any(type(m).__name__ in ['CrossAttention','SpatialTransformer','PolarizationEncoder'] for m in self.modules())

    def get_parameters(self):
        return self.parameters()

    def forward(self,x,y,context=None):
        assert x.shape[1:]==(3,256,256) and y.shape[1:]==(16,256,256)
        t=torch.randint(0,self.num_timesteps,(x.shape[0],),device=x.device)
        return self.p_losses(x,self.cond_proj(y),y,t,None)

    @torch.no_grad()
    def p_sample_loop(self,y,clip_denoised=True,sample_mid_step=False):
        endpoint=self.cond_proj(y);img=endpoint
        for i in tqdm(range(len(self.steps)),desc='BBDM sampling'):
            img,_=self.p_sample(img,endpoint,y,None,i,clip_denoised)
        return img
