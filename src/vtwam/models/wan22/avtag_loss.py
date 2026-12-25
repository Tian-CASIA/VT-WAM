"""Contact-gated AVTAG (Action–Visual–Tactile Attention Guidance)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn.functional as F

_MODE_TACTILE_GT_VISUAL = "tactile_gt_visual"
_SUPERVISION_VIDEO_ALIGNED = "video_aligned"
_SUPERVISION_ALL_STEPS = "all_steps"
_LAYER_REDUCE_MEAN = "mean"
_LAYER_PRESET_ALL = "all"


@dataclass
class TactileGtVisualParams:
    lambda_: float = 0.05
    loss_warmup_steps: int = 0
    margin: float = 0.0
    ranking_soft: bool = False


@dataclass
class AvtagConfig:
    label_key: str = "contact_label"
    supervision: str = _SUPERVISION_ALL_STEPS
    action_video_freq_ratio: int = 4
    contact_only: bool = True
    contact_threshold: float = 0.5
    layers: tuple[int, ...] | str = _LAYER_PRESET_ALL
    layer_reduce: str = _LAYER_REDUCE_MEAN
    epsilon: float = 1e-6
    mode: str = _MODE_TACTILE_GT_VISUAL
    tactile_gt_visual: TactileGtVisualParams = field(default_factory=TactileGtVisualParams)
    stop_env_key_grad: bool = False

    @classmethod
    def from_dict(cls, raw: Optional[dict[str, Any]]) -> Optional["AvtagConfig"]:
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise ValueError(f"`loss.avtag` must be a dict, got {type(raw)}.")
        if not bool(raw.get("enabled", False)):
            return None

        supervision = str(raw.get("supervision", _SUPERVISION_ALL_STEPS)).strip().lower()
        if supervision not in {_SUPERVISION_VIDEO_ALIGNED, _SUPERVISION_ALL_STEPS}:
            raise ValueError(
                "`loss.avtag.supervision` must be one of "
                f"{{'{_SUPERVISION_VIDEO_ALIGNED}', '{_SUPERVISION_ALL_STEPS}'}}, got {supervision!r}."
            )

        ratio = int(raw.get("action_video_freq_ratio", 4))
        if ratio <= 0:
            raise ValueError(
                f"`loss.avtag.action_video_freq_ratio` must be > 0, got {ratio}."
            )

        layers_raw = raw.get("layers", _LAYER_PRESET_ALL)
        if isinstance(layers_raw, str):
            key = layers_raw.strip().lower()
            if key == _LAYER_PRESET_ALL:
                layers: tuple[int, ...] | str = key
            else:
                raise ValueError(
                    "`loss.avtag.layers` must be 'all' or explicit layer indices, "
                    f"got {layers_raw!r}."
                )
        else:
            if isinstance(layers_raw, int):
                layers_raw = [layers_raw]
            if not isinstance(layers_raw, (list, tuple)) or len(layers_raw) == 0:
                raise ValueError(
                    "`loss.avtag.layers` must be 'all', a non-empty list of indices, "
                    "or a single int."
                )
            layers = tuple(int(x) for x in layers_raw)

        layer_reduce = str(raw.get("layer_reduce", _LAYER_REDUCE_MEAN)).strip().lower()
        if layer_reduce != _LAYER_REDUCE_MEAN:
            raise ValueError("`loss.avtag.layer_reduce` must be 'mean'.")

        mode = str(raw.get("mode", _MODE_TACTILE_GT_VISUAL)).strip().lower()
        if mode != _MODE_TACTILE_GT_VISUAL:
            raise ValueError("`loss.avtag.mode` must be 'tactile_gt_visual'.")

        tgv_raw = raw.get("tactile_gt_visual", {}) or {}
        if not isinstance(tgv_raw, dict):
            raise ValueError("`loss.avtag.tactile_gt_visual` must be a dict.")
        tactile_gt_visual = TactileGtVisualParams(
            lambda_=float(tgv_raw.get("lambda", tgv_raw.get("lambda_", 0.05))),
            loss_warmup_steps=max(0, int(tgv_raw.get("loss_warmup_steps", 0))),
            margin=float(tgv_raw.get("margin", 0.0)),
            ranking_soft=bool(tgv_raw.get("ranking_soft", False)),
        )

        contact_only = bool(raw.get("contact_only", True))
        stop_env_key_grad = bool(raw.get("stop_env_key_grad", False))

        return cls(
            label_key=str(raw.get("label_key", "contact_label")),
            supervision=supervision,
            action_video_freq_ratio=ratio,
            contact_only=contact_only,
            contact_threshold=float(raw.get("contact_threshold", 0.5)),
            layers=layers,
            layer_reduce=layer_reduce,
            epsilon=float(raw.get("epsilon", 1e-6)),
            mode=mode,
            tactile_gt_visual=tactile_gt_visual,
            stop_env_key_grad=stop_env_key_grad,
        )


def build_avtag_config(raw: Optional[dict[str, Any]]) -> Optional[AvtagConfig]:
    return AvtagConfig.from_dict(raw)


def resolve_layer_indices(layers: tuple[int, ...] | str, num_layers: int) -> list[int]:
    if num_layers <= 0:
        raise ValueError(f"`num_layers` must be > 0, got {num_layers}.")
    if isinstance(layers, str):
        key = layers.strip().lower()
        n = int(num_layers)
        if key == _LAYER_PRESET_ALL:
            return list(range(n))
        raise ValueError(f"Unsupported layers preset {layers!r}; use 'all' or int indices.")
    out: list[int] = []
    for layer in layers:
        idx = int(layer)
        if idx < 0:
            idx = int(num_layers) + idx
        if idx < 0 or idx >= int(num_layers):
            raise ValueError(
                f"Invalid avtag layer index {layer!r} for num_layers={num_layers}."
            )
        out.append(idx)
    return sorted(set(out))


def _video_aligned_supervision_mask(
    t_action: int,
    *,
    device: torch.device,
    ratio: int,
) -> torch.Tensor:
    if t_action <= 0:
        raise ValueError(f"`t_action` must be > 0, got {t_action}.")
    idx = torch.arange(t_action, device=device)
    return (idx % int(ratio)) == (int(ratio) - 1)


def _expand_label_to_action_steps(
    label: torch.Tensor,
    *,
    batch_size: int,
    t_action: int,
    device: torch.device,
) -> torch.Tensor:
    label = label.to(device=device, dtype=torch.float32)
    if label.ndim == 1:
        if batch_size != 1:
            raise ValueError(
                f"`contact_label` must be [B,T]=[{batch_size},{t_action}] for batch_size>1, "
                f"got {tuple(label.shape)}."
            )
        if int(label.shape[0]) != t_action:
            raise ValueError(f"`contact_label` length must be {t_action}, got {int(label.shape[0])}.")
        label = label.unsqueeze(0)
    elif label.ndim == 2:
        if int(label.shape[0]) != batch_size or int(label.shape[1]) != t_action:
            raise ValueError(f"`contact_label` must be [{batch_size},{t_action}], got {tuple(label.shape)}.")
    else:
        raise ValueError(f"`contact_label` must be 1D or 2D, got shape {tuple(label.shape)}.")
    return label.clamp(0.0, 1.0)


def align_label_to_action_steps(
    label: torch.Tensor,
    *,
    batch_size: int,
    t_action: int,
    cfg: AvtagConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    contact_tgt = _expand_label_to_action_steps(
        label,
        batch_size=batch_size,
        t_action=t_action,
        device=device,
    )
    if cfg.supervision == _SUPERVISION_ALL_STEPS:
        sup_mask = torch.ones((batch_size, t_action), device=device, dtype=torch.bool)
    else:
        step_mask = _video_aligned_supervision_mask(
            t_action,
            device=device,
            ratio=cfg.action_video_freq_ratio,
        )
        sup_mask = step_mask.view(1, t_action).expand(batch_size, t_action)
    return contact_tgt, sup_mask


def compute_action_vt_probs(
    q_cat: torch.Tensor,
    k_cat: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    video_seq_len: int,
    tactile_seq_len: int,
    action_seq_len: int,
    num_heads: int,
    epsilon: float = 1e-6,
    stop_env_key_grad: bool = False,
) -> torch.Tensor:
    """Action-token attention shares over visual and tactile keys."""
    bsz = int(q_cat.shape[0])
    sv, st = int(video_seq_len), int(tactile_seq_len)
    action_start = sv + st
    sa = int(q_cat.shape[1]) - action_start
    if sa <= 0:
        raise ValueError(
            f"Invalid action slice: total_q={int(q_cat.shape[1])}, video={sv}, tactile={st}."
        )
    if int(action_seq_len) != sa:
        raise ValueError(
            f"`action_seq_len`={int(action_seq_len)} does not match inferred action length {sa}."
        )

    hidden = int(q_cat.shape[-1])
    num_heads = int(num_heads)
    if hidden % num_heads != 0:
        raise ValueError(f"hidden dim {hidden} not divisible by num_heads={num_heads}.")
    head_dim = hidden // num_heads
    k_len = sv + st
    if int(k_cat.shape[1]) < k_len:
        raise ValueError(
            f"k_cat length {int(k_cat.shape[1])} is shorter than video+tactile length {k_len}."
        )

    q_a = q_cat[:, action_start:, :]
    q = q_a.reshape(bsz, sa, num_heads, head_dim).permute(0, 2, 1, 3).float()
    k_src = k_cat[:, :k_len, :]
    if bool(stop_env_key_grad):
        k_src = k_src.detach()
    k = k_src.reshape(bsz, k_len, num_heads, head_dim).permute(0, 2, 1, 3).float()

    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(head_dim))
    mask = attention_mask.to(device=scores.device, dtype=torch.bool)
    expected_mask_shape = (int(q_cat.shape[1]), int(k_cat.shape[1]))
    if mask.shape != expected_mask_shape:
        raise ValueError(
            f"attention_mask shape {tuple(mask.shape)} != {expected_mask_shape}."
        )
    action_mask = mask[action_start : action_start + sa, :k_len]
    scores = scores.masked_fill(
        ~action_mask.view(1, 1, sa, k_len),
        torch.finfo(scores.dtype).min,
    )
    attn = torch.softmax(scores, dim=-1)
    attn_mean = attn.mean(dim=1)

    alpha_v = attn_mean[:, :, :sv].sum(dim=-1)
    if st > 0:
        alpha_t = attn_mean[:, :, sv : sv + st].sum(dim=-1)
    else:
        alpha_t = torch.zeros_like(alpha_v)

    denom = alpha_v + alpha_t + float(epsilon)
    p_v = alpha_v / denom
    p_t = alpha_t / denom
    return torch.stack([p_v, p_t], dim=-1)


def _masked_mean(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    if values.shape != valid.shape:
        raise ValueError(f"values/valid shape mismatch: {tuple(values.shape)} vs {tuple(valid.shape)}.")
    valid_f = valid.to(dtype=values.dtype)
    denom = valid_f.sum().clamp(min=1.0)
    return (values * valid_f).sum() / denom


def _per_step_loss(
    p: torch.Tensor,
    contact_tgt: torch.Tensor,
    valid: torch.Tensor,
    cfg: AvtagConfig,
) -> torch.Tensor:
    p_v = p[..., 0]
    p_t = p[..., 1]
    tgv = cfg.tactile_gt_visual
    ranking_gap = float(tgv.margin) + p_v - p_t
    return F.softplus(ranking_gap) if tgv.ranking_soft else F.relu(ranking_gap)


def _layer_weights(layer_indices: list[int], cfg: AvtagConfig) -> dict[int, float]:
    w = 1.0 / max(len(layer_indices), 1)
    return {layer: w for layer in layer_indices}


def effective_avtag_lambda(cfg: AvtagConfig, global_step: int) -> float:
    warmup = int(cfg.tactile_gt_visual.loss_warmup_steps)
    lam = float(cfg.tactile_gt_visual.lambda_)
    if int(global_step) < warmup:
        return 0.0
    return lam


def build_avtag_valid_mask(
    sup_mask: torch.Tensor,
    contact_tgt: torch.Tensor,
    action_is_pad: Optional[torch.Tensor],
    cfg: AvtagConfig,
) -> torch.Tensor:
    """Mask for supervised contact-phase action tokens."""
    valid = sup_mask.to(device=contact_tgt.device, dtype=torch.bool)
    if action_is_pad is not None:
        valid = valid & (~action_is_pad.to(device=contact_tgt.device, dtype=torch.bool))
    if cfg.contact_only:
        valid = valid & (contact_tgt >= float(cfg.contact_threshold))
    return valid


def compute_avtag_loss(
    p_by_layer: dict[int, torch.Tensor],
    contact_tgt: torch.Tensor,
    sup_mask: torch.Tensor,
    action_is_pad: Optional[torch.Tensor],
    cfg: AvtagConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    if not p_by_layer:
        zero = torch.zeros((), device=contact_tgt.device, dtype=contact_tgt.dtype)
        return zero, {
            "avtag_p_t_mean": 0.0,
            "avtag_p_v_mean": 0.0,
        }

    valid = build_avtag_valid_mask(sup_mask, contact_tgt, action_is_pad, cfg)

    layer_indices = sorted(int(k) for k in p_by_layer.keys())
    weights = _layer_weights(layer_indices, cfg)
    layer_losses: list[torch.Tensor] = []
    p_t_all: list[torch.Tensor] = []
    p_v_all: list[torch.Tensor] = []

    for layer in layer_indices:
        p = p_by_layer[layer]
        if p.shape[:2] != contact_tgt.shape:
            raise ValueError(
                f"Layer {layer} p shape {tuple(p.shape)} != contact_tgt {tuple(contact_tgt.shape)}."
            )
        step = _per_step_loss(p, contact_tgt, valid, cfg)
        layer_losses.append(weights[layer] * _masked_mean(step, valid))
        p_t_all.append(p[..., 1][valid])
        p_v_all.append(p[..., 0][valid])

    loss = torch.stack(layer_losses).sum()
    if valid.any():
        p_t_mean = torch.cat(p_t_all).mean()
        p_v_mean = torch.cat(p_v_all).mean()
    else:
        device = contact_tgt.device
        dtype = contact_tgt.dtype
        p_t_mean = torch.zeros((), device=device, dtype=dtype)
        p_v_mean = torch.zeros((), device=device, dtype=dtype)

    metrics = {
        "avtag_p_t_mean": float(p_t_mean.detach().item()),
        "avtag_p_v_mean": float(p_v_mean.detach().item()),
    }
    return loss, metrics
