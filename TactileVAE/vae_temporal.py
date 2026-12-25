# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from typing import List, Literal

import numpy as np

from causal_decoder import ImplicitTactileDecoder, TactileDecoder
from temporal_encoder import TactileEncoder


class DiagonalGaussianDistribution(object):
    def __init__(self, parameters, deterministic=False, post_sample=None):
        self.parameters = parameters
        self.mean, self.logvar = torch.chunk(parameters, 2, dim=1)
        self.logvar = torch.clamp(self.logvar, -30.0, 20.0)
        self.deterministic = deterministic
        self.std = torch.exp(0.5 * self.logvar)
        self.var = torch.exp(self.logvar)
        if self.deterministic:
            self.var = self.std = torch.zeros_like(self.mean).to(
                device=self.parameters.device
            )
        self.post_sample=post_sample if post_sample is not None else lambda x: x

    def sample(self):
        x = self.mean + self.std * torch.randn(self.mean.shape).to(
            device=self.parameters.device
        )
        x=self.post_sample(x)
        return x

    def kl(self, other=None):
        if self.deterministic:
            return torch.Tensor([0.0])
        else:
            if other is None:
                return 0.5 * torch.sum(
                    torch.pow(self.mean, 2) + self.var - 1.0 - self.logvar,
                    dim=[1, 2, 3],
                )
            else:
                return 0.5 * torch.sum(
                    torch.pow(self.mean - other.mean, 2) / other.var
                    + self.var / other.var
                    - 1.0
                    - self.logvar
                    + other.logvar,
                    dim=[1, 2, 3],
                )

    def nll(self, sample, dims=[1, 2, 3]):
        if self.deterministic:
            return torch.Tensor([0.0])
        logtwopi = np.log(2.0 * np.pi)
        return 0.5 * torch.sum(
            logtwopi + self.logvar + torch.pow(sample - self.mean, 2) / self.var,
            dim=dims,
        )

    def mode(self):
        return self.mean


def make_coord(shape):
    yy, xx = torch.meshgrid(
        torch.arange(shape[0], dtype=torch.float32),
        torch.arange(shape[1], dtype=torch.float32),
        indexing='ij'
    )
    norm_x = 2.0 * xx / (shape[1] - 1) - 1.0
    norm_y = 2.0 * yy / (shape[0] - 1) - 1.0
    grid = torch.stack((norm_x, norm_y), dim=-1)
    vgrid = grid.unsqueeze(0)

    return vgrid

class TemporalTactileVAE(nn.Module):
    def __init__(
        self,
        input_dim: int=3,
        latent_dim: int=16,
        hidden_state: int=64,
        time_compression_ratio: int=4,
        spatial_compression_ratio: int=4,
        decoder_mode: Literal["recon", "implicit"] = "implicit",
        sample_points: List=[128, 74],
        load_ckpt_path=None,
    ):
        super().__init__()
        self.decoder_mode = decoder_mode
        self.sample_points = sample_points

        self.encoder = TactileEncoder(
                in_channels=input_dim,
                latent_dim=latent_dim,
                hidden_channels=hidden_state,
        )

        self.fc_mu = nn.Linear(latent_dim, latent_dim)
        self.fc_logvar = nn.Linear(latent_dim, latent_dim)

        if self.decoder_mode == 'recon':
            self.decoder = TactileDecoder(
                    in_channels=latent_dim,
                    out_channels=input_dim,
                    hidden_channels=hidden_state,
                    time_compression_ratio=time_compression_ratio,
                    spatial_compression_ratio=spatial_compression_ratio,
            )
        elif self.decoder_mode == 'implicit':
            self.decoder = ImplicitTactileDecoder(
                    in_channels=latent_dim,
                    out_channels=input_dim,
                    hidden_channels=hidden_state,
                    time_compression_ratio=time_compression_ratio,
                    spatial_compression_ratio=spatial_compression_ratio,
            )
        for m in [self.fc_mu, self.fc_logvar]:
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
        if load_ckpt_path is not None:
            state_dict = torch.load(
                load_ckpt_path, map_location="cpu", weights_only=False
            )
            if isinstance(state_dict, dict):
                for key in ("state_dict", "model", "model_state_dict"):
                    if key in state_dict and isinstance(state_dict[key], dict):
                        state_dict = state_dict[key]
                        break
            self.load_state_dict(state_dict, strict=True)
        else:
            assert False, "No checkpoint path provided"

    def _encode(self, batch):
        mu, logvar = self.encoder(batch)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, vgrid=None):
        if  self.decoder_mode == 'implicit':
            if vgrid is None:
                vgrid = make_coord(shape=[36, 20])
                vgrid = vgrid.repeat(z.shape[0], 1, 1, 1).to(z.device,dtype=z.dtype)
            out = self.decoder(z, vgrid)
            out = rearrange(out, '(b t) (h w) c -> b c t h w', b=z.shape[0], h=36, w=20)
        else:
            out = self.decoder(z)
        return out

    def calculate_loss(self, batch, val=False):
        mu, logvar = self.encode(batch)
        z = self.reparameterize(mu, logvar)
        if self.decoder_mode == 'recon':
            recon = self.decode(z)
            loss, recon_loss, kl = self.loss_function(recon, batch, mu, logvar)
        elif self.decoder_mode == 'implicit':
            gt = list()
            if not val:
                vgrid = make_coord(shape=self.sample_points)
            else:
                vgrid = make_coord(shape=[36, 20])
            vgrid = vgrid.repeat(batch.shape[0], 1, 1, 1).to(z.device)
            recon = self.decode(z, vgrid)

            batch = rearrange(batch, 'b c t h w -> t b c h w')
            for i in range(batch.shape[0]):
                batch_i = batch[i, ...]
                gt_i = F.grid_sample(batch_i, vgrid, padding_mode='border', align_corners=True, mode='bilinear').permute(0, 2, 3, 1)
                gt.append(gt_i.view(gt_i.shape[0], -1, gt_i.shape[-1]).unsqueeze(1))
            gt = torch.cat(gt, dim=1).view(-1, recon.shape[1], recon.shape[2])

            loss, recon_loss, kl = self.loss_function(recon, gt, mu, logvar)
        return loss, recon_loss, kl

    def get_latent(self, batch):
        mu, logvar = self._encode(batch)
        z = self.reparameterize(mu, logvar)
        return z

    def encode(self, batch):
        mu, logvar = self._encode(batch)
        x=torch.cat([mu, logvar], dim=1)
        posterior = DiagonalGaussianDistribution(x, post_sample=None)
        return posterior

    def get_recon(self, batch, implicit=False):
        mu, logvar = self._encode(batch)
        z = self.reparameterize(mu, logvar)
        if not implicit:
            recon = self.decode(z)
        else:
            vgrid = make_coord(shape=[36, 20])
            vgrid = vgrid.repeat(batch.shape[0], 1, 1, 1).to(z.device)
            recon = self.decode(z, vgrid).unsqueeze(0).permute(0, 3, 1, 2)
            B, C, T, L = recon.shape
            recon = recon.view(B, C, T, 36, 20)
        return recon

    @staticmethod
    def kl_divergence(mu, logvar):
        return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    def loss_function(self, recon_x, x, mu, logvar, beta=1e-6):
        recon_loss = F.mse_loss(recon_x, x, reduction='mean')
        kl = self.kl_divergence(mu, logvar)
        loss = recon_loss + beta * kl
        return loss, recon_loss, kl
