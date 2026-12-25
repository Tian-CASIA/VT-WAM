"""Latte-format normalizer utilities for tactile deformation volumes."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import torch


def _tactile_vae_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _ensure_lattee_tactile_shim(tactile_vae_root: Path) -> None:
    if "lattee.tactile_dataset.tactile_preprocess" in sys.modules:
        nu = sys.modules.get("lattee.tactile_dataset.normalizer_util")
        if nu is not None:
            sys.modules.setdefault("normalizer_util", nu)
        return
    norm_path = tactile_vae_root / "tactilevae_normalizer" / "normalizer_util.py"
    tp_path = tactile_vae_root / "tactilevae_normalizer" / "tactile_preprocess.py"
    if not norm_path.is_file() or not tp_path.is_file():
        raise FileNotFoundError(
            f"tac_deform Latte normalizer shim requires TactileVAE/tactilevae_normalizer "
            f"under {tactile_vae_root} (got norm={norm_path.is_file()} tp={tp_path.is_file()})."
        )

    def _ensure_pkg(name: str) -> types.ModuleType:
        if name in sys.modules:
            return sys.modules[name]
        m = types.ModuleType(name)
        m.__path__ = []
        sys.modules[name] = m
        return m

    _ensure_pkg("lattee")
    _ensure_pkg("lattee.tactile_dataset")

    spec = importlib.util.spec_from_file_location("lattee.tactile_dataset.normalizer_util", norm_path)
    if spec is None or spec.loader is None:
        raise ImportError("normalizer_util spec")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["lattee.tactile_dataset.normalizer_util"] = mod
    spec.loader.exec_module(mod)
    sys.modules.setdefault("normalizer_util", mod)

    spec2 = importlib.util.spec_from_file_location("lattee.tactile_dataset.tactile_preprocess", tp_path)
    if spec2 is None or spec2.loader is None:
        raise ImportError("tactile_preprocess spec")
    mod2 = importlib.util.module_from_spec(spec2)
    sys.modules["lattee.tactile_dataset.tactile_preprocess"] = mod2
    spec2.loader.exec_module(mod2)


def load_tac_deform_latte_normalizer(pth: str, *, device: str | torch.device) -> Any:
    """Load full ``LinearNormalizer`` from ``tactilevae_normalizer.pth`` (``nn.Module``), moved to ``device`` in float32."""
    tac_root = _tactile_vae_repo_root() / "TactileVAE"
    _ensure_lattee_tactile_shim(tac_root)
    from lattee.tactile_dataset.tactile_preprocess import load_linear_normalizer_from_checkpoint

    norm = load_linear_normalizer_from_checkpoint(pth, map_location="cpu")
    norm = norm.to(device=torch.device(device), dtype=torch.float32)
    norm.train(False)
    for p in norm.parameters():
        p.requires_grad_(False)
    return norm


def normalize_deform_volume_b6thw(vol: torch.Tensor, norm: Any, *, key: str = "tactile") -> torch.Tensor:
    """Map physical ``[B,6,T,36,20]`` volumes into the TactileVAE normalization space."""
    from lattee.tactile_dataset.tactile_preprocess import preprocess_tactile_raw_to_tchw

    if vol.ndim != 5 or vol.shape[1] != 6:
        raise ValueError(f"expected [B,6,T,H,W], got {tuple(vol.shape)}")
    B, _, T, H, W = vol.shape
    if W != 20 or H < 35:
        raise ValueError(f"expected H>=35 W=20, got H={H} W={W}")
    dev, dt = vol.device, vol.dtype
    thwc = vol[:, :, :, :35, :].permute(0, 2, 3, 4, 1).reshape(B * T, 35, 20, 6).contiguous()
    thwc = thwc.to(device=dev, dtype=torch.float32)
    t_chw = preprocess_tactile_raw_to_tchw(thwc, norm, key=key)
    if t_chw.ndim != 4 or int(t_chw.shape[0]) != B * T or int(t_chw.shape[1]) != 6:
        raise RuntimeError(f"unexpected preprocess output shape {tuple(t_chw.shape)} for B={B} T={T}")
    h36, w20 = int(t_chw.shape[2]), int(t_chw.shape[3])
    if w20 != 20:
        raise RuntimeError(f"preprocess output W must be 20, got {tuple(t_chw.shape)}")
    out = t_chw.reshape(B, T, 6, h36, w20).permute(0, 2, 1, 3, 4).contiguous()
    return out.to(device=dev, dtype=dt)


def unnormalize_deform_volume_b6thw(vol: torch.Tensor, norm: Any, *, key: str = "tactile") -> torch.Tensor:
    """Map normalized TactileVAE output volumes back to physical units."""
    _ensure_lattee_tactile_shim(_tactile_vae_repo_root() / "TactileVAE")
    from lattee.tactile_dataset.tactile_preprocess import (
        get_tactile_field,
        unnormalize_tactile_bcthw,
    )

    dev, dt = vol.device, vol.dtype
    field = get_tactile_field(norm, key=key)
    v = vol.float().to(device=dev, dtype=torch.float32)
    out = unnormalize_tactile_bcthw(v, field)
    return out.to(device=dev, dtype=dt)
