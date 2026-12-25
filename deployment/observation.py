"""Convert robot numpy observations into VT-WAM inference tensors."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

from vtwam.models.tactile_deform_utils import deform_flat_pair_to_volume

logger = logging.getLogger(__name__)


def _ensure_uint8_rgb(arr: np.ndarray, *, name: str) -> np.ndarray:
    x = np.asarray(arr)
    if x.ndim != 3 or x.shape[2] != 3:
        raise ValueError(f"{name} must be HxWx3 RGB, got shape {x.shape}")
    if x.dtype != np.uint8:
        x = np.clip(x, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(x)


def wrist_numpy_to_input_image(
    wrist: np.ndarray,
    *,
    video_size: tuple[int, int],
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Wrist RGB uint8 -> ``[1, 3, H, W]`` float in [0, 1] (matches training transforms)."""
    rgb = _ensure_uint8_rgb(wrist, name="wrist")
    pil = Image.fromarray(rgb, mode="RGB")
    video = TF.to_tensor(pil).unsqueeze(0)
    h, w = int(video_size[0]), int(video_size[1])
    video = TF.resize(video, [h, w], antialias=True)
    if video.shape[-2] % 16 != 0 or video.shape[-1] % 16 != 0:
        logger.warning(
            "input_image HxW=%sx%s is not divisible by 16; Wan VAE may fail.",
            video.shape[-2],
            video.shape[-1],
        )
    return video.to(device=device, dtype=dtype)


def build_tactile_deform_volume(
    tactile1_deform: np.ndarray,
    tactile2_deform: np.ndarray,
    *,
    num_video_frames: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Pair of deform arrays -> ``[1, 6, T, 36, 20]``."""
    t1 = np.asarray(tactile1_deform, dtype=np.float32)
    t2 = np.asarray(tactile2_deform, dtype=np.float32)
    if t1.ndim == 2:
        t1 = t1[np.newaxis, ...]
    if t2.ndim == 2:
        t2 = t2[np.newaxis, ...]
    for name, arr in (("tactile1_deform", t1), ("tactile2_deform", t2)):
        if arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError(f"`{name}` must be [T, 700, 3] or [700, 3], got {arr.shape}")
        if int(arr.shape[1]) != 700:
            raise ValueError(f"`{name}` must have N=700 (35x20), got N={arr.shape[1]}")
    if t1.shape[0] != t2.shape[0]:
        raise ValueError(f"tactile deform T mismatch: {t1.shape[0]} vs {t2.shape[0]}")
    tlen = int(t1.shape[0])
    if tlen not in (1, int(num_video_frames)):
        raise ValueError(
            f"Deform T={tlen} must be 1 or num_video_frames={num_video_frames}."
        )
    vol = deform_flat_pair_to_volume(torch.from_numpy(t1), torch.from_numpy(t2))
    return vol.unsqueeze(0).to(device=device, dtype=dtype)


def normalize_proprio_numpy(state: np.ndarray, processor: Any) -> torch.Tensor:
    state_meta = processor.shape_meta["state"]
    if len(state_meta) != 1:
        raise ValueError("Expected exactly one state key in shape_meta['state'].")
    state_key = state_meta[0]["key"]
    batch = {"state": {state_key: torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)}}
    batch = processor.action_state_transform(batch)
    batch = processor.normalizer.forward(batch)
    return batch["state"][state_key]


def denormalize_action_tensor(action: torch.Tensor, processor: Any) -> np.ndarray:
    if action.ndim == 2:
        action = action.unsqueeze(0)
    if action.ndim != 3:
        raise ValueError(f"Expected action [B,T,D], got {tuple(action.shape)}")
    action_meta = processor.shape_meta["action"]
    if len(action_meta) != 1:
        raise ValueError("Expected exactly one action key in shape_meta['action'].")
    action_key = action_meta[0]["key"]
    batch = {
        "action": action,
        "state": torch.zeros(
            (action.shape[0], processor.num_obs_steps, processor.proprio_output_dim),
            dtype=action.dtype,
            device=action.device,
        ),
    }
    batch = processor.action_state_merger.backward(batch)
    batch = processor.normalizer.backward(batch)
    if processor.action_state_transforms is not None:
        for trans in reversed(processor.action_state_transforms):
            batch = trans.backward(batch)
    return batch["action"][action_key][0].detach().cpu().numpy()


def load_cached_text_context(
    prompt: str,
    cache_dir: str | Path,
    context_len: int,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load precomputed T5 context (same files as training ``text_embeds_cache/``)."""
    cache_dir = Path(cache_dir)
    hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    cache_path = cache_dir / f"{hashed}.t5_len{context_len}.wan22ti2v5b.pt"
    if not cache_path.is_file():
        raise FileNotFoundError(
            f"Missing text embedding cache for prompt hash {hashed}: {cache_path}. "
            "Run scripts/precompute_text_embeds.py or copy data/text_embeds_cache/."
        )
    payload = torch.load(cache_path, map_location="cpu")
    context = payload["context"].to(device=device, dtype=dtype)
    context_mask = payload["mask"].bool().to(device=device)
    if context.ndim == 2:
        context = context.unsqueeze(0)
    if context_mask.ndim == 1:
        context_mask = context_mask.unsqueeze(0)
    return context, context_mask
