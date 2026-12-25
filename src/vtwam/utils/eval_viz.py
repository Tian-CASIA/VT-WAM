from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from .logging_config import get_logger
from .video_io import save_mp4

logger = get_logger(__name__)

_TACTILE_UTIL_ROOT = Path(__file__).resolve().parents[3] / "TactileVAE"


def eval_strip_resize_to_height(strip: torch.Tensor, target_h: int) -> torch.Tensor:
    if strip.ndim != 4 or strip.shape[0] != 3:
        raise ValueError(f"Expected strip [3,T,H,W], got {tuple(strip.shape)}")
    _, _, h, w = strip.shape
    if h == target_h:
        return strip
    new_w = max(1, int(round(w * (target_h / float(h)))))
    x = strip.permute(1, 0, 2, 3).contiguous()
    y = F.interpolate(x, size=(target_h, new_w), mode="bilinear", align_corners=False)
    return y.permute(1, 0, 2, 3).contiguous()


def eval_strip_cat_horizontal(parts: Sequence[torch.Tensor], *, gap_px: int = 4) -> torch.Tensor:
    if not parts:
        raise ValueError("eval_strip_cat_horizontal: empty parts")
    t = int(parts[0].shape[1])
    if any(int(p.shape[1]) != t for p in parts):
        raise ValueError("All strips must share the same T for horizontal concat.")
    device, dtype = parts[0].device, parts[0].dtype
    h_max = max(int(p.shape[2]) for p in parts)
    gap = max(0, int(gap_px))
    resized = [eval_strip_resize_to_height(p, h_max) for p in parts]
    chunks: list[torch.Tensor] = []
    for i, p in enumerate(resized):
        chunks.append(p)
        if i < len(resized) - 1 and gap > 0:
            chunks.append(torch.zeros(3, t, h_max, gap, device=device, dtype=dtype))
    return torch.cat(chunks, dim=3).contiguous()


def _eval_font(size: int = 15) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        try:
            return ImageFont.truetype(path, int(size))
        except OSError:
            continue
    return ImageFont.load_default()


def pil_add_eval_header(
    body: Image.Image,
    *,
    title: str,
    subtitle: str | None = None,
    col_labels: tuple[str, ...] | None = None,
) -> Image.Image:
    bw = int(body.width)
    bg = (248, 248, 248)
    fg = (24, 24, 24)
    font_title = _eval_font(17)
    font_col = _eval_font(13)
    font_sub = _eval_font(14)
    pad = 6

    scratch = Image.new("RGB", (max(320, bw), 120), bg)
    dr = ImageDraw.Draw(scratch)

    def _tw_th(text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
        if not text:
            return 0, 0
        l, t, r, b = dr.textbbox((0, 0), text, font=font)
        return int(r - l), int(b - t)

    y = int(pad)
    dr.text(((bw - _tw_th(title, font_title)[0]) // 2, y), title, font=font_title, fill=fg)
    y += _tw_th(title, font_title)[1] + max(2, pad // 2)
    if subtitle:
        dr.text(((bw - _tw_th(subtitle, font_sub)[0]) // 2, y), subtitle, font=font_sub, fill=fg)
        y += _tw_th(subtitle, font_sub)[1] + max(2, pad // 2)
    if col_labels:
        n = max(1, len(col_labels))
        seg = float(bw) / float(n)
        row_h = 0
        for j, lab in enumerate(col_labels):
            lw, lh = _tw_th(lab, font_col)
            row_h = max(row_h, lh)
            cx = int((j + 0.5) * seg)
            dr.text((int(cx - lw / 2), y), lab, font=font_col, fill=fg)
        y += row_h + max(2, pad // 2)
    h_top = int(y + pad)

    out = Image.new("RGB", (bw, h_top + body.height), bg)
    dr2 = ImageDraw.Draw(out)

    def _tw2(text: str, font: ImageFont.ImageFont) -> tuple[int, int]:
        if not text:
            return 0, 0
        l, t, r, b = dr2.textbbox((0, 0), text, font=font)
        return int(r - l), int(b - t)

    y2 = int(pad)
    dr2.text(((bw - _tw2(title, font_title)[0]) // 2, y2), title, font=font_title, fill=fg)
    y2 += _tw2(title, font_title)[1] + max(2, pad // 2)
    if subtitle:
        dr2.text(((bw - _tw2(subtitle, font_sub)[0]) // 2, y2), subtitle, font=font_sub, fill=fg)
        y2 += _tw2(subtitle, font_sub)[1] + max(2, pad // 2)
    if col_labels:
        n = max(1, len(col_labels))
        seg = float(bw) / float(n)
        for j, lab in enumerate(col_labels):
            lw, _lh = _tw2(lab, font_col)
            cx = int((j + 0.5) * seg)
            dr2.text((int(cx - lw / 2), y2), lab, font=font_col, fill=fg)
    out.paste(body, (0, h_top))
    return out


def tactile_deform_volume_to_eval_np(vol: torch.Tensor) -> np.ndarray:
    """``[6,T,36,20]`` or ``[1,6,T,36,20]`` -> ``(T,35,20,6)`` float32."""
    if vol.ndim == 5:
        vol = vol[0]
    v = vol.detach().float().cpu().numpy()
    v = np.transpose(v, (1, 2, 3, 0))
    return v[:, :35, :, :].astype(np.float32, copy=False)


def _cosine_sim_last_dim(a: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Cosine similarity on the last dimension; invalid (small norm) entries become NaN."""
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    raw_shape = a.shape
    channel = raw_shape[-1]
    a_flat = a.reshape(-1, channel)
    b_flat = b.reshape(-1, channel)
    na = np.linalg.norm(a_flat, axis=-1)
    nb = np.linalg.norm(b_flat, axis=-1)
    sim = np.zeros((a_flat.shape[0],), dtype=np.float64)
    invalid = (na < eps) | (nb < eps)
    sim[invalid] = np.nan
    valid = ~invalid
    div = na * nb
    div[~valid] = eps
    sim[valid] = ((a_flat[:, None, :] @ b_flat[:, :, None])[..., 0, 0] / div)[valid]
    sim = np.clip(sim, -1.0, 1.0)
    return sim.reshape(raw_shape[:-1])


def _tactile_cosine_sim_per_frame(pred_np: np.ndarray, gt_np: np.ndarray, eps: float = 1e-2) -> np.ndarray:
    """``(T,H,W,6)`` -> ``(T,)``: left/right 3-vectors cosine, then nanmean over H,W and hands."""
    al, ar = pred_np[..., :3], pred_np[..., 3:]
    bl, br = gt_np[..., :3], gt_np[..., 3:]
    cos_both = np.stack(
        [_cosine_sim_last_dim(al, bl, eps=eps), _cosine_sim_last_dim(ar, br, eps=eps)],
        axis=-1,
    )
    return np.nanmean(cos_both, axis=(1, 2, 3))


def _validate_tac_deform_pair(pred_np: np.ndarray, gt_np: np.ndarray, *, metric: str) -> tuple[int, int]:
    if pred_np.shape != gt_np.shape:
        raise ValueError(f"tac_deform {metric}: pred/gt shape mismatch {pred_np.shape} vs {gt_np.shape}")
    if pred_np.ndim != 4 or pred_np.shape[-1] != 6:
        raise ValueError(f"tac_deform {metric}: expected (T,H,W,6), got {pred_np.shape}")
    t = int(gt_np.shape[0])
    return t, t


def compute_tac_deform_l2(pred_np: np.ndarray, gt_np: np.ndarray, *, n_obs_steps: int = 1) -> float:
    """Mean per-frame MSE on future frames ``[K:T]`` (eval metric ``tac_deform_l2``)."""
    t, _ = _validate_tac_deform_pair(pred_np, gt_np, metric="l2")
    k = int(n_obs_steps)
    if not (0 <= k < t):
        raise ValueError(f"tac_deform l2: require 0 <= n_obs_steps < T (T={t}); got {k}")
    per_frame = np.mean((pred_np - gt_np) ** 2, axis=(1, 2, 3))
    return float(np.mean(per_frame[k:t]))


def compute_tac_deform_cos(pred_np: np.ndarray, gt_np: np.ndarray, *, n_obs_steps: int = 1) -> float:
    """Mean per-frame cosine similarity on future frames ``[K:T]`` (eval metric ``tac_deform_cos``)."""
    t, _ = _validate_tac_deform_pair(pred_np, gt_np, metric="cos")
    k = int(n_obs_steps)
    if not (0 <= k < t):
        raise ValueError(f"tac_deform cos: require 0 <= n_obs_steps < T (T={t}); got {k}")
    per_frame = _tactile_cosine_sim_per_frame(pred_np, gt_np)
    return float(np.nanmean(per_frame[k:t]))


def _ensure_tactile_util_on_syspath() -> None:
    p = str(_TACTILE_UTIL_ROOT)
    if _TACTILE_UTIL_ROOT.is_dir() and p not in sys.path:
        sys.path.insert(0, p)


def _tacdeform_quiver_pil_frames(
    pred_np: np.ndarray,
    gt_np: np.ndarray,
    *,
    plt_pred: bool,
    quiver_kwargs: Optional[dict] = None,
) -> Optional[list[Image.Image]]:
    try:
        _ensure_tactile_util_on_syspath()
        from tactile_util import tactile_quiver_frames_to_pil

        kw = {"plt_gt": True, "plt_pred": plt_pred, "dpi": 120}
        if quiver_kwargs:
            kw.update(quiver_kwargs)
        return tactile_quiver_frames_to_pil(pred_np, gt_np, **kw)
    except Exception as err:
        logger.warning("Failed to build tac_deform quiver PIL frames: %s", err, exc_info=True)
        return None


_TAC_DEFORM_QUIVER_KWARGS = dict(
    legend_first="Prediction",
    legend_second="GT",
    title_middle="Prediction & GT",
)


def save_tac_deform_quiver_eval_video(
    *,
    sample: dict,
    pred: dict,
    eval_dir: str,
    global_step: int,
    process_index: int,
    fps: int = 8,
) -> Optional[str]:
    """Save tac_deform quiver MP4 (Prediction vs GT) under ``eval/tac_deform/``."""
    if "tactile_deform_volume" not in sample:
        return None

    tac_deform_dir = Path(eval_dir) / "tac_deform"
    tac_deform_dir.mkdir(parents=True, exist_ok=True)
    out_path = tac_deform_dir / f"step_{global_step:06d}_rank_{process_index:03d}_tacdeform_quiver.mp4"

    gt_np = tactile_deform_volume_to_eval_np(sample["tactile_deform_volume"][0])
    pred_vol = pred.get("tactile_deform_volume")
    frames: Optional[list[Image.Image]] = None

    if pred_vol is not None:
        pred_np = tactile_deform_volume_to_eval_np(pred_vol)
        frames = _tacdeform_quiver_pil_frames(
            pred_np,
            gt_np,
            plt_pred=True,
            quiver_kwargs=_TAC_DEFORM_QUIVER_KWARGS,
        )
        if frames:
            frames = [
                pil_add_eval_header(
                    f,
                    title="Tactile Deformation Prediction",
                    col_labels=("Prediction vs GT",),
                )
                for f in frames
            ]
    else:
        logger.warning(
            "Eval tac_deform quiver: infer output has no tactile_deform_volume; saving GT only."
        )
        frames = _tacdeform_quiver_pil_frames(
            gt_np.copy(),
            gt_np,
            plt_pred=False,
            quiver_kwargs=dict(legend_second="GT", title_middle="GT"),
        )
        if frames:
            frames = [
                pil_add_eval_header(
                    f,
                    title="Tactile Deformation Prediction",
                    subtitle="GT only (no prediction)",
                    col_labels=("GT",),
                )
                for f in frames
            ]

    if not frames:
        logger.warning("Eval tac_deform quiver: no PIL frames built (rank=%d).", process_index)
        return None
    try:
        save_mp4(frames, str(out_path), fps=fps)
        logger.info("Saved tac_deform quiver eval video: %s", out_path)
        return str(out_path)
    except Exception as err:
        logger.error("Failed to save tac_deform quiver eval video (%s): %s", out_path, err, exc_info=True)
        return None
