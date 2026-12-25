"""Utilities for tac_deform: flat [T,700,3] -> [6,T,36,20] and TactileVAE latent spatial pad/crop."""

from __future__ import annotations

import logging
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def deform_flat_pair_to_volume(
    t1: torch.Tensor,
    t2: torch.Tensor,
    *,
    spatial_hw: tuple[int, int] = (35, 20),
    grid_hw: tuple[int, int] = (36, 20),
) -> torch.Tensor:
    """Stack two deform streams into one tactile volume ``[6, T, H, W]`` (no batch dim).

    Each input is ``[T, N, 3]`` with ``N = spatial_hw[0] * spatial_hw[1]`` (e.g. 700 = 35*20).
    Per-frame layout is ``N`` row-major over ``(H_sp, W_sp)``; channels are last (3).
    Pads bottom/right with zeros so ``(H_sp,W_sp) -> grid_hw`` (default 35x20 -> 36x20),
    then concatenates both sensors on the channel dimension -> 6 channels.
    """
    th, tw = spatial_hw
    gh, gw = grid_hw
    n = th * tw
    for name, t in (("tactile1_deform", t1), ("tactile2_deform", t2)):
        if t.ndim != 3 or t.shape[-1] != 3:
            raise ValueError(f"`{name}` must be [T, N, 3], got {tuple(t.shape)}")
        if int(t.shape[1]) != n:
            raise ValueError(
                f"`{name}` has N={t.shape[1]} but expected N={th}*{tw}={n} for spatial_hw={spatial_hw}."
            )
    t1 = t1.float()
    t2 = t2.float()
    tlen = int(t1.shape[0])
    v1 = t1.reshape(tlen, th, tw, 3).permute(3, 0, 1, 2).contiguous()
    v2 = t2.reshape(tlen, th, tw, 3).permute(3, 0, 1, 2).contiguous()
    pad_h = gh - th
    pad_w = gw - tw
    if pad_h < 0 or pad_w < 0:
        raise ValueError(f"grid_hw={grid_hw} must be >= spatial_hw={spatial_hw}")
    if pad_h != 0 or pad_w != 0:
        v1 = F.pad(v1, (0, pad_w, 0, pad_h))
        v2 = F.pad(v2, (0, pad_w, 0, pad_h))
    return torch.cat([v1, v2], dim=0)


def tac_deform_decoded_frames_per_latent_frame() -> int:
    """``TemporalTactileVAE`` uses two temporal ×2 upsamples in the decoder → **pixel T = 4 × latent T**."""
    return 4


def tac_deform_latent_frames_from_pixel_t(pixel_t: int, *, wan_temporal_downsample: int = 4) -> int:
    """Match Wan VAE latent length: ``(T_pix - 1) // 4 + 1`` (same as ``VTWAM`` ``latent_t``)."""
    t = int(pixel_t)
    f = int(wan_temporal_downsample)
    return (t - 1) // f + 1 if t > 0 else 0


def tac_deform_pixel_t_after_vae_decode(latent_t: int) -> int:
    """Pixel-time length produced by ``TemporalTactileVAE.decode`` given latent time depth (empirically ``4 * latent_t``)."""
    return tac_deform_decoded_frames_per_latent_frame() * int(latent_t)


def align_tac_deform_volume_to_video_frames(vol: torch.Tensor, target_pixel_t: int) -> torch.Tensor:
    """``[B,6,T_dec,H,W]`` → ``[B,6,target_pixel_t,H,W]``.

    **Why:** tactile encoder uses two temporal stride-2 downsamples, so latent ``L`` matches Wan
    ``(T_video-1)//4+1``. The implicit decoder upsamples latent time by **×4**, giving
    ``T_dec = 4*L``, which equals ``T_video`` only when ``T_video % 4 == 0``. Otherwise
    ``T_dec > T_video`` (e.g. ``T_video=13`` → ``L=4`` → ``T_dec=16``). Wrist video / dataset
    deform volumes use **``T_video``**; we **crop the temporal prefix** to that length so pred/GT
    and metrics stay on the same timeline. If ``T_dec < target`` (unusual), repeat-last-frame pad.
    """
    if vol.ndim != 5:
        raise ValueError(f"expected vol [B,6,T,H,W], got {tuple(vol.shape)}")
    tgt = int(target_pixel_t)
    if tgt <= 0:
        raise ValueError(f"target_pixel_t must be positive, got {tgt}")
    cur = int(vol.shape[2])
    if cur == tgt:
        return vol
    if cur > tgt:
        logger.warning(
            "tac_deform: decoded volume time T=%s > wrist T=%s; cropping prefix to align with video.",
            cur,
            tgt,
        )
        return vol[:, :, :tgt, :, :].contiguous()
    pad_n = tgt - cur
    logger.warning(
        "tac_deform: decoded volume time T=%s < wrist T=%s; padding %s frames (repeat last).",
        cur,
        tgt,
        pad_n,
    )
    last = vol[:, :, -1:, :, :]
    return torch.cat([vol, last.expand(-1, -1, pad_n, -1, -1)], dim=2).contiguous()


def apply_tactile_vae_latent_spatial(z: torch.Tensor, layout: str) -> torch.Tensor:
    """``z`` is ``[B, C, T, H, W]`` (e.g. H=W=5 from TactileVAE on 36x20 input). ``layout``:

    - ``none``: no change (caller must ensure divisibility by DiT patch).
    - ``pad10x6``: pad H,W from ``9x5`` -> ``10x6`` (right/bottom zeros).
    - ``crop8x4``: crop to top-left ``8x4``.
    """
    key = str(layout).strip().lower()
    if key in {"", "none"}:
        return z
    if key == "pad10x6":
        _, _, _, h, w = z.shape
        if h > 10 or w > 6:
            raise ValueError(f"pad10x6 expects H<=10,W<=6 before pad, got H={h},W={w}")
        pad_h = 10 - h
        pad_w = 6 - w
        if pad_h < 0 or pad_w < 0:
            raise ValueError(f"Cannot pad negative: h={h},w={w}")
        return F.pad(z, (0, pad_w, 0, pad_h, 0, 0))
    if key == "crop8x4":
        return z[..., :8, :4]
    raise ValueError(f"Unknown tactile_vae_latent_layout: {layout!r}")
