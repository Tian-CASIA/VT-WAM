"""Load frozen ``TemporalTactileVAE`` from the repo ``TactileVAE/`` package (no pip install)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn


def tactile_vae_code_dir() -> Path:
    """``VT-WAM/TactileVAE`` next to ``src/``."""
    return Path(__file__).resolve().parents[3] / "TactileVAE"


def load_temporal_tactile_vae(ckpt_path: str, *, device: str, torch_dtype: torch.dtype) -> nn.Module:
    """Import ``TemporalTactileVAE`` from ``TactileVAE/vae_temporal.py`` and load ``ckpt_path``."""
    root = tactile_vae_code_dir()
    if not root.is_dir():
        raise FileNotFoundError(f"TactileVAE code directory not found: {root}")
    p = str(root)
    inserted = False
    if p not in sys.path:
        sys.path.insert(0, p)
        inserted = True
    try:
        from vae_temporal import TemporalTactileVAE

        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(raw, dict):
            for key in ("state_dict", "model", "model_state_dict"):
                if key in raw and isinstance(raw[key], dict):
                    raw = raw[key]
                    break
        if not isinstance(raw, dict):
            raise TypeError(f"Unexpected checkpoint type: {type(raw)}")
        sd = raw
        enc_w = sd["encoder.conv_in.conv.weight"]
        input_dim = int(enc_w.shape[1])
        hidden_state = int(enc_w.shape[0])
        latent_dim = int(sd["encoder.conv_out.conv.weight"].shape[0] // 2)
        dec_in = int(sd["decoder.conv_in.conv.weight"].shape[1])
        if dec_in != latent_dim:
            raise ValueError(f"latent_dim mismatch: encoder {latent_dim} vs decoder {dec_in}")
        decoder_mode = "implicit" if "decoder.fc_p.weight" in sd else "recon"
        vae = TemporalTactileVAE(
            load_ckpt_path=str(ckpt_path),
            input_dim=input_dim,
            latent_dim=latent_dim,
            hidden_state=hidden_state,
            time_compression_ratio=4,
            spatial_compression_ratio=4,
            decoder_mode=decoder_mode,
        )
    finally:
        if inserted:
            try:
                sys.path.remove(p)
            except ValueError:
                pass
    vae = vae.to(device=device, dtype=torch_dtype)
    vae.eval()
    for p_ in vae.parameters():
        p_.requires_grad_(False)
    return vae
