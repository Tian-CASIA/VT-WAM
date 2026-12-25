from pathlib import Path
from typing import Any, Optional, Sequence, Union

from omegaconf import OmegaConf

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from vtwam.utils.action_phys_metrics import flow_match_estimate_x0, physical_action_l1_l2_denorm
from vtwam.utils.logging_config import get_logger

from .action_dit import ActionDiT
from .helpers.loader import load_wan22_ti2v_5b_components
from .mot import MoT, build_mot_attention_mask_three_experts_first_frame_anchor
from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler

logger = get_logger(__name__)

TACTILE_DEFORM_ENCODE_MODE_SPLIT_F0_F18 = "split_f0_f18"
TACTILE_DEFORM_ENCODE_MODES = frozenset({TACTILE_DEFORM_ENCODE_MODE_SPLIT_F0_F18})


def _pad_flow_match_schedule(
    timesteps: torch.Tensor,
    deltas: torch.Tensor,
    n_target: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad shorter FM schedules with (t=0, δ=0) so coupled experts can run max(n_i) iterations.

    Extra steps are no-ops for that modality (``step(..., δ=0)`` is identity) while other experts
    may still denoise. **Note:** the full MoT forward still runs each iteration whenever any expert
    needs updating, so wall time is still driven by the longest schedule in joint mode.
    """
    n = int(timesteps.shape[0])
    if n > n_target:
        raise ValueError(f"Inference schedule length ({n}) exceeds n_target ({n_target}).")
    if n == n_target:
        return timesteps, deltas
    pad = n_target - n
    device, dtype = timesteps.device, timesteps.dtype
    z = torch.zeros((pad,), device=device, dtype=dtype)
    return torch.cat([timesteps, z], dim=0), torch.cat([deltas, z], dim=0)


class VTWAM(torch.nn.Module):
    """MoT world model with video/action experts."""

    def __init__(
        self,
        video_expert,
        action_expert: ActionDiT,
        mot: MoT,
        vae,
        text_encoder=None,
        tokenizer=None,
        text_dim: Optional[int] = None,
        proprio_dim: Optional[int] = None,
        tactile_expert=None,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        loss_lambda_tactile: float = 1.0,
        tactile_vae=None,
        tactile_latent_proj: Optional[torch.nn.Module] = None,
        tactile_vae_latent_layout: str = "pad10x6",
        tactile_reference_normalizer_pth: Optional[str] = None,
        action_tactile_attn_mode: str = "full",
        video_tactile_attn_mode: str = "off",
        video_tactile_window: int = 1,
        mot_attention_topology: str = "asymmetric",
        avtag_config: Optional[dict] = None,
        processor_action_dim: int = 7,
        tactile_deform_encode_mode: str = TACTILE_DEFORM_ENCODE_MODE_SPLIT_F0_F18,
    ):
        super().__init__()
        self.video_expert = video_expert
        self.action_expert = action_expert
        self.tactile_expert = tactile_expert
        self.mot = mot
        self.dit = self.mot

        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        if text_dim is None:
            if self.text_encoder is None:
                raise ValueError("`text_dim` is required when `text_encoder` is not loaded.")
            text_dim = int(self.text_encoder.dim)
        self.text_dim = int(text_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        if self.proprio_dim is not None:
            self.proprio_encoder = nn.Linear(self.proprio_dim, self.text_dim).to(torch_dtype)
        else:
            self.proprio_encoder = None

        self.train_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_train_shift,
        )
        self.infer_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_infer_shift,
        )
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_train_shift,
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_infer_shift,
        )

        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.loss_lambda_video = float(loss_lambda_video)
        self.loss_lambda_action = float(loss_lambda_action)
        self.loss_lambda_tactile = float(loss_lambda_tactile)
        self._action_metrics_processor = None

        self.tactile_vae = tactile_vae
        self.tactile_latent_proj = tactile_latent_proj
        self.tactile_vae_latent_layout = str(tactile_vae_latent_layout).strip().lower()
        self.tactile_reference_normalizer_pth = (
            None if tactile_reference_normalizer_pth is None else str(tactile_reference_normalizer_pth).strip() or None
        )

        action_tactile_attn_mode = str(action_tactile_attn_mode).strip().lower()
        if self.tactile_expert is None and action_tactile_attn_mode == "full":
            raise ValueError(
                "`action_tactile_attn_mode='full'` requires a tactile expert (3E MoT); "
                "no `tactile_expert` is loaded."
            )
        if self.tactile_expert is not None and action_tactile_attn_mode != "full":
            raise ValueError(
                "`action_tactile_attn_mode` must be 'full' for the paper VT-WAM model, "
                f"got {action_tactile_attn_mode!r}."
            )
        if self.tactile_expert is None and action_tactile_attn_mode != "first_frame":
            raise ValueError(
                "`action_tactile_attn_mode` must be 'first_frame' for visual-only WAM, "
                f"got {action_tactile_attn_mode!r}."
            )
        self.action_tactile_attn_mode = action_tactile_attn_mode

        video_tactile_attn_mode = str(video_tactile_attn_mode).strip().lower()
        if video_tactile_attn_mode != "off":
            raise ValueError(
                "`video_tactile_attn_mode` must be 'off' for the paper asymmetric VT-WAM mask, "
                f"got {video_tactile_attn_mode!r}."
            )
        video_tactile_window = int(video_tactile_window)
        if video_tactile_window < 0:
            raise ValueError(
                f"`video_tactile_window` must be >= 0, got {video_tactile_window}."
            )
        self.video_tactile_attn_mode = video_tactile_attn_mode
        self.video_tactile_window = video_tactile_window
        self.mot_attention_topology = str(mot_attention_topology or "asymmetric").strip().lower()
        if self.mot_attention_topology != "asymmetric":
            raise ValueError(
                "`mot_attention_topology` must be 'asymmetric' for the paper VT-WAM model, "
                f"got {self.mot_attention_topology!r}."
            )

        _tdem = str(tactile_deform_encode_mode or TACTILE_DEFORM_ENCODE_MODE_SPLIT_F0_F18).strip().lower()
        if self.tactile_expert is not None:
            if _tdem not in TACTILE_DEFORM_ENCODE_MODES:
                raise ValueError(
                    "`tactile_deform_encode_mode` must be 'split_f0_f18' for the paper VT-WAM model, "
                    f"got {_tdem!r}."
                )
            self.tactile_deform_encode_mode = _tdem
        else:
            self.tactile_deform_encode_mode = TACTILE_DEFORM_ENCODE_MODE_SPLIT_F0_F18
        self._tac_split_lat_t_first: Optional[int] = None
        self._tac_split_lat_t_second: Optional[int] = None

        from .avtag_loss import build_avtag_config

        self.avtag_cfg = build_avtag_config(avtag_config)
        if self.avtag_cfg is not None:
            if self.tactile_expert is None:
                raise ValueError(
                    "`loss.avtag.enabled=true` requires a 3E MoT with tactile expert."
                )
            if not hasattr(self, "_avtag_global_step"):
                self._avtag_global_step = 0

        self.to(self.device)

    def set_action_metrics_processor(self, processor) -> None:
        """Optional LeRobot processor for ``train/action_l1`` and ``train/action_l2`` (physical space)."""
        self._action_metrics_processor = processor

    @classmethod
    def from_wan22_pretrained(
        cls,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        model_id: str = "Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        tokenizer_max_len: int = 512,
        load_text_encoder: bool = True,
        proprio_dim: Optional[int] = None,
        redirect_common_files: bool = True,
        video_dit_config: dict[str, Any] | None = None,
        action_dit_config: dict[str, Any] | None = None,
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        mot_checkpoint_mixed_attn: bool = True,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        loss_lambda_tactile: float = 1.0,
        tactile_dit_config: dict[str, Any] | None = None,
        tactile_vae_ckpt: str | None = None,
        tactile_vae_latent_layout: str = "pad10x6",
        tactile_latent_adapter: str = "conv1x1",
        tactile_reference_normalizer_pth: Optional[str] = None,
        action_tactile_attn_mode: str = "full",
        video_tactile_attn_mode: str = "off",
        video_tactile_window: int = 1,
        mot_attention_topology: str = "asymmetric",
        avtag_config: Optional[dict] = None,
        processor_action_dim: int = 7,
        tactile_deform_encode_mode: str = TACTILE_DEFORM_ENCODE_MODE_SPLIT_F0_F18,
    ):
        if video_dit_config is None:
            raise ValueError("`video_dit_config` is required for VTWAM.from_wan22_pretrained().")
        if "text_dim" not in video_dit_config:
            raise ValueError("`video_dit_config['text_dim']` is required for VTWAM.")

        components = load_wan22_ti2v_5b_components(
            device=device,
            torch_dtype=torch_dtype,
            model_id=model_id,
            tokenizer_model_id=tokenizer_model_id,
            tokenizer_max_len=tokenizer_max_len,
            redirect_common_files=redirect_common_files,
            dit_config=video_dit_config,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            load_text_encoder=load_text_encoder,
        )

        video_expert = components.dit
        action_expert = ActionDiT.from_pretrained(
            action_dit_config=action_dit_config,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
        )
        if int(action_expert.num_heads) != int(video_expert.num_heads):
            raise ValueError("ActionDiT `num_heads` must match video expert for MoT mixed attention.")
        if int(action_expert.attn_head_dim) != int(video_expert.attn_head_dim):
            raise ValueError("ActionDiT `attn_head_dim` must match video expert for MoT mixed attention.")
        if int(len(action_expert.blocks)) != int(len(video_expert.blocks)):
            raise ValueError("ActionDiT `num_layers` must match video expert.")

        tactile_expert = None
        if tactile_dit_config is not None:
            tac_cfg = tactile_dit_config
            if OmegaConf.is_config(tac_cfg):
                tac_cfg = OmegaConf.to_container(tac_cfg, resolve=True)
            tac_cfg = dict(tac_cfg)
            tactile_mode = str(tac_cfg.pop("tactile_dit_mode", "tactile_dit")).strip().lower()
            if tactile_mode != "tactile_dit":
                raise ValueError(
                    "`tactile_dit_config.tactile_dit_mode` must be 'tactile_dit' for the paper model, "
                    f"got {tactile_mode!r}."
                )
            from .tactile_dit import TactileDiT

            tactile_expert = TactileDiT.from_video_action_experts(
                tac_cfg=tac_cfg,
                video_expert=video_expert,
                action_expert=action_expert,
                device=device,
                torch_dtype=torch_dtype,
            )
            if int(tactile_expert.num_heads) != int(video_expert.num_heads):
                raise ValueError(
                    "Tactile expert `num_heads` must match video expert for MoT mixed attention."
                )
            if int(tactile_expert.attn_head_dim) != int(video_expert.attn_head_dim):
                raise ValueError(
                    "Tactile expert `attn_head_dim` must match video expert for MoT mixed attention."
                )
            if int(len(tactile_expert.blocks)) != int(len(video_expert.blocks)):
                raise ValueError("Tactile expert `num_layers` must match video expert.")

        mixtures: dict[str, Any] = {"video": video_expert, "action": action_expert}
        if tactile_expert is not None:
            mixtures["tactile"] = tactile_expert
        mot = MoT(
            mixtures=mixtures,
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        )

        tactile_vae_latent_layout = str(tactile_vae_latent_layout).strip().lower()
        tactile_latent_adapter = str(tactile_latent_adapter).strip().lower()
        tactile_vae_mod = None
        tactile_latent_proj_mod = None
        if tactile_expert is not None:
            if tactile_vae_ckpt is None or not str(tactile_vae_ckpt).strip():
                raise ValueError("`tactile_vae_ckpt` is required when `tactile_expert` is set.")
            if tactile_latent_adapter != "conv1x1":
                raise ValueError(
                    "Currently only `tactile_latent_adapter='conv1x1'` is supported for deform "
                    f"(16ch TactileVAE latent -> Wan `in_dim`), got {tactile_latent_adapter!r}."
                )
            from vtwam.models.tactile_vae_runtime import load_temporal_tactile_vae

            tactile_vae_mod = load_temporal_tactile_vae(
                str(tactile_vae_ckpt).strip(), device=device, torch_dtype=torch_dtype
            )
            latent_c = int(tactile_vae_mod.decoder.conv_in.conv.weight.shape[1])
            dit_in = int(video_dit_config["in_dim"])
            tactile_latent_proj_mod = nn.Conv3d(latent_c, dit_in, kernel_size=1).to(device=device, dtype=torch_dtype)
            nn.init.xavier_uniform_(tactile_latent_proj_mod.weight)
            if tactile_latent_proj_mod.bias is not None:
                nn.init.zeros_(tactile_latent_proj_mod.bias)

        model = cls(
            video_expert=video_expert,
            action_expert=action_expert,
            tactile_expert=tactile_expert,
            mot=mot,
            vae=components.vae,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            text_dim=int(video_dit_config["text_dim"]),
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_train_shift=video_train_shift,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_video=loss_lambda_video,
            loss_lambda_action=loss_lambda_action,
            loss_lambda_tactile=loss_lambda_tactile,
            tactile_vae=tactile_vae_mod,
            tactile_latent_proj=tactile_latent_proj_mod,
            tactile_vae_latent_layout=tactile_vae_latent_layout,
            tactile_reference_normalizer_pth=tactile_reference_normalizer_pth,
            action_tactile_attn_mode=action_tactile_attn_mode,
            video_tactile_attn_mode=video_tactile_attn_mode,
            video_tactile_window=video_tactile_window,
            mot_attention_topology=mot_attention_topology,
            avtag_config=avtag_config,
            processor_action_dim=processor_action_dim,
            tactile_deform_encode_mode=tactile_deform_encode_mode,
        )
        if tactile_expert is not None:
            from vtwam.models.tactile_deform_latte_normalizer import load_tac_deform_latte_normalizer

            norm_pt = str(tactile_reference_normalizer_pth or "").strip()
            if not norm_pt:
                raise ValueError(
                    "`tactile_reference_normalizer_pth` is required when `tactile_expert` is set "
                    "(Latte tactile LinearNormalizer, e.g. checkpoints/tactile_vae/tactilevae_normalizer.pth) so tac_deform "
                    "is normalized before TemporalTactileVAE.encode and unnormalized after decode."
                )
            if not Path(norm_pt).is_file():
                raise FileNotFoundError(f"tactile_reference_normalizer_pth does not exist: {norm_pt}")
            model.add_module(
                "tactile_deform_latte_normalizer",
                load_tac_deform_latte_normalizer(norm_pt, device=device),
            )
        model.model_paths = {
            "video_dit": components.dit_path,
            "vae": components.vae_path,
            "text_encoder": components.text_encoder_path,
            "tokenizer": components.tokenizer_path,
            "action_dit_backbone": (
                "SKIPPED_PRETRAIN" if skip_dit_load_from_pretrain else action_dit_pretrained_path
            ),
        }
        if getattr(model, "tactile_reference_normalizer_pth", None):
            model.model_paths["tactile_reference_normalizer_pth"] = model.tactile_reference_normalizer_pth
        return model

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self.mot.to(*args, **kwargs)
        if self.text_encoder is not None:
            self.text_encoder.to(*args, **kwargs)
        self.vae.to(*args, **kwargs)
        if self.tactile_vae is not None:
            self.tactile_vae.to(*args, **kwargs)
        if self.tactile_latent_proj is not None:
            self.tactile_latent_proj.to(*args, **kwargs)
        tac_n = getattr(self, "tactile_deform_latte_normalizer", None)
        if tac_n is not None:
            tac_n.to(*args, **kwargs)
        return self

    def normalize_tac_deform_volume_for_vae(self, vol: torch.Tensor) -> torch.Tensor:
        """Physical ``[B,6,T,36,20]`` → Latte-normalized volume for ``TemporalTactileVAE.encode``."""
        norm = getattr(self, "tactile_deform_latte_normalizer", None)
        if norm is None:
            raise RuntimeError(
                "tactile_deform_latte_normalizer is missing; tactile expert requires tactile_reference_normalizer_pth."
            )
        from vtwam.models.tactile_deform_latte_normalizer import normalize_deform_volume_b6thw

        return normalize_deform_volume_b6thw(vol, norm)

    def unnormalize_tac_deform_volume(self, vol: torch.Tensor) -> torch.Tensor:
        """VAE output in normalized tactile space → physical ``[B,6,T,H,W]`` (for infer / vis / metrics)."""
        norm = getattr(self, "tactile_deform_latte_normalizer", None)
        if norm is None:
            raise RuntimeError("tactile_deform_latte_normalizer is missing.")
        from vtwam.models.tactile_deform_latte_normalizer import unnormalize_deform_volume_b6thw

        return unnormalize_deform_volume_b6thw(vol, norm)

    def _prepare_tac_deform_volume_for_infer_encode(
        self, vol: torch.Tensor, *, num_video_frames: int
    ) -> torch.Tensor:
        """Pixel-volume prep before ``_encode_tac_deform_volume_to_latents48`` at inference."""
        tac_t = int(vol.shape[2])
        nvf = int(num_video_frames)
        if tac_t == nvf:
            return vol
        if tac_t == 1:
            return vol
        if tac_t != nvf:
            raise ValueError(
                f"`input_tactile_deform_volume` T={tac_t} must equal num_video_frames={nvf} "
                "for VT-WAM tactile deformation encoding."
            )
        return vol

    @torch.no_grad()
    def _ensure_tac_split_latent_dims_probed(self) -> None:
        """Fill ``_tac_split_lat_t_{first,second}`` latent time depths after ``tactile_latent_proj``."""
        if self._tac_split_lat_t_first is not None:
            return
        if self.tactile_vae is None or self.tactile_latent_proj is None:
            raise RuntimeError("tactile_vae / tactile_latent_proj required for split probe.")
        from vtwam.models.tactile_deform_utils import apply_tactile_vae_latent_spatial

        b, dev, dt = 1, self.device, self.torch_dtype
        layout = str(self.tactile_vae_latent_layout).strip().lower()
        v0 = torch.zeros((b, 6, 1, 36, 20), device=dev, dtype=dt)
        v1 = torch.zeros((b, 6, 8, 36, 20), device=dev, dtype=dt)
        v0 = self.normalize_tac_deform_volume_for_vae(v0)
        v1 = self.normalize_tac_deform_volume_for_vae(v1)
        z0 = self.tactile_vae.encode(v0).mode()
        z1 = self.tactile_vae.encode(v1).mode()
        z0 = apply_tactile_vae_latent_spatial(z0, layout)
        z1 = apply_tactile_vae_latent_spatial(z1, layout)
        lat0 = self.tactile_latent_proj(z0)
        lat1 = self.tactile_latent_proj(z1)
        self._tac_split_lat_t_first = int(lat0.shape[2])
        self._tac_split_lat_t_second = int(lat1.shape[2])
        logger.info(
            "[VTWAM] split_f0_f18 probe: latent_t_first=%s latent_t_second=%s (after proj).",
            self._tac_split_lat_t_first,
            self._tac_split_lat_t_second,
        )

    @torch.no_grad()
    def _encode_tac_deform_split_from_normalized(
        self,
        vol_n: torch.Tensor,
        *,
        num_video_frames: Optional[int],
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        """``split_f0_f18``: two encodes on normalized volume, concat latent time (lat48)."""
        from vtwam.models.tactile_deform_utils import apply_tactile_vae_latent_spatial

        tac_t = int(vol_n.shape[2])
        b, _, _, h, w = vol_n.shape
        if h != 36 or w != 20:
            raise ValueError(f"split_f0_f18 expects H=W grid 36×20, got {h}×{w}.")
        if tac_t == 1:
            if num_video_frames is None or int(num_video_frames) < 2:
                raise ValueError(
                    "split_f0_f18 with T=1 volume requires ``num_video_frames`` >= 2 "
                    "(to size the zero-filled tail chunk for latent shape parity)."
                )
            nvf = int(num_video_frames)
            vol0 = vol_n[:, :, 0:1, :, :].contiguous()
            tail = torch.zeros((b, 6, nvf - 1, 36, 20), device=vol_n.device, dtype=vol_n.dtype)
            vol_rest = self.normalize_tac_deform_volume_for_vae(tail)
        elif tac_t >= 2:
            vol0 = vol_n[:, :, 0:1, :, :].contiguous()
            vol_rest = vol_n[:, :, 1:, :, :].contiguous()
        else:
            raise ValueError(f"split_f0_f18: unexpected tactile T={tac_t}.")

        z0 = self.tactile_vae.encode(vol0).mode()
        zh, zw = int(z0.shape[-2]), int(z0.shape[-1])
        z1 = self.tactile_vae.encode(vol_rest).mode()
        layout = str(self.tactile_vae_latent_layout).strip().lower()
        z0 = apply_tactile_vae_latent_spatial(z0, layout)
        z1 = apply_tactile_vae_latent_spatial(z1, layout)
        lat48 = torch.cat([self.tactile_latent_proj(z0), self.tactile_latent_proj(z1)], dim=2)
        return lat48, (zh, zw)

    @staticmethod
    def _check_resize_height_width(height, width, num_frames):
        if height % 16 != 0:
            height = (height + 15) // 16 * 16
        if width % 16 != 0:
            width = (width + 15) // 16 * 16
        if num_frames % 4 != 1:
            num_frames = (num_frames + 3) // 4 * 4 + 1
        return height, width, num_frames

    @torch.no_grad()
    def encode_prompt(self, prompt: Union[str, Sequence[str]]):
        if self.text_encoder is None or self.tokenizer is None:
            raise ValueError(
                "Prompt encoding requires loaded text encoder/tokenizer. "
                "Set `load_text_encoder=true` or provide precomputed `context/context_mask`."
            )
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device, dtype=torch.bool)
        prompt_emb = self.text_encoder(ids, mask)
        seq_lens = mask.gt(0).sum(dim=1).long()
        for i, v in enumerate(seq_lens):
            prompt_emb[i, v:] = 0
        mask = torch.ones_like(mask)
        return prompt_emb.to(device=self.device), mask

    def _append_proprio_to_context(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.proprio_encoder is None or proprio is None:
            return context, context_mask
        if proprio.ndim != 2:
            raise ValueError(f"`proprio` must be 2D [B, D], got shape {tuple(proprio.shape)}")
        if self.proprio_dim is None or proprio.shape[1] != self.proprio_dim:
            raise ValueError(
                f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}"
            )
        proprio_token = self.proprio_encoder(
            proprio.to(device=self.device, dtype=context.dtype).unsqueeze(1)
        ).to(dtype=context.dtype)
        proprio_mask = torch.ones((context_mask.shape[0], 1), dtype=torch.bool, device=context_mask.device)
        return (
            torch.cat([context, proprio_token], dim=1),
            torch.cat([context_mask, proprio_mask], dim=1),
        )

    def _package_infer_action_output(self, latents_action_row: torch.Tensor) -> dict[str, torch.Tensor]:
        action_out = latents_action_row.detach().to(device="cpu", dtype=torch.float32)
        return {"action": action_out}

    def _mainline_inference_modes(self) -> tuple[str, ...]:
        at_mode = str(getattr(self, "action_tactile_attn_mode", "first_frame")).strip().lower()
        vt_mode = str(getattr(self, "video_tactile_attn_mode", "off")).strip().lower()
        if vt_mode != "off":
            return ()
        if self.tactile_expert is None:
            return ("joint", "action_cached")
        if at_mode == "full":
            return ("joint", "visual_cache")
        return ()

    def _enforce_mainline_inference_mode(self, inference_mode: str) -> None:
        allowed = self._mainline_inference_modes()
        if inference_mode in allowed:
            return
        at_mode = str(getattr(self, "action_tactile_attn_mode", "first_frame")).strip().lower()
        vt_mode = str(getattr(self, "video_tactile_attn_mode", "off")).strip().lower()
        raise ValueError(
            f"inference_mode={inference_mode!r} is disabled for the current mainline policy "
            f"(AT={at_mode!r}, VT={vt_mode!r}). "
            f"Allowed modes are {allowed or 'none'}: "
            "VT-WAM uses visual_cache for control and joint for visual-tactile prediction."
        )

    @torch.no_grad()
    def _encode_video_latents(self, video_tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        z = self.vae.encode(
            video_tensor,
            device=self.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )
        return z

    @torch.no_grad()
    def _encode_input_image_latents_tensor(self, input_image: torch.Tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        image = input_image.to(device=self.device)[0].unsqueeze(1)
        z = self.vae.encode([image], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        if isinstance(z, list):
            z = z[0].unsqueeze(0)
        return z

    def _encode_first_frame_video_latents(
        self,
        input_image: torch.Tensor,
        *,
        tiled: bool = False,
        training: bool,
    ) -> torch.Tensor:
        return self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)

    def _decode_latents(self, latents, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        video_tensor = self.vae.decode(latents, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        video_tensor = video_tensor.squeeze(0).detach().float().clamp(-1, 1)
        video_tensor = ((video_tensor + 1.0) * 127.5).to(torch.uint8).cpu()
        frames = []
        for t in range(video_tensor.shape[1]):
            frame = video_tensor[:, t].permute(1, 2, 0).numpy()
            frames.append(Image.fromarray(frame))
        return frames

    def build_inputs(self, sample, tiled: bool = False):
        video = sample["video"]
        if "context" not in sample or "context_mask" not in sample:
            raise ValueError(
                "VTWAM training requires `sample['context']` and `sample['context_mask']`."
            )
        context = sample["context"]
        context_mask = sample["context_mask"]
        proprio = sample.get("proprio", None)
        if video.ndim != 5:
            raise ValueError(f"`sample['video']` must be 5D [B, 3, T, H, W], got shape {tuple(video.shape)}")
        if video.shape[1] != 3:
            raise ValueError(f"`sample['video']` channel dimension must be 3, got shape {tuple(video.shape)}")

        batch_size, _, num_frames, height, width = video.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"Video spatial dims must be multiples of 16, got H={height}, W={width}"
            )
        if num_frames % 4 != 1:
            raise ValueError(f"Video T must satisfy T % 4 == 1, got T={num_frames}")
        if num_frames <= 1:
            raise ValueError(f"Video T must be > 1 for action-conditioned training, got T={num_frames}")

        if "action" not in sample:
            raise ValueError("`sample['action']` is required for VTWAM training.")

        action = sample["action"]
        if action.ndim != 3:
            raise ValueError(f"`sample['action']` must be 3D [B, T, a_dim], got shape {tuple(action.shape)}")
        action_horizon = int(action.shape[1])
        if action_horizon % (num_frames - 1) != 0:
            raise ValueError(
                f"`sample['action']` temporal dimension must be divisible by video transitions ({num_frames - 1}), got {action_horizon}"
            )

        action_is_pad = sample.get("action_is_pad", None)
        if action_is_pad is not None:
            if action_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['action_is_pad']` must be 2D [B, T], got shape {tuple(action_is_pad.shape)}"
                )
            if action_is_pad.shape[0] != batch_size or action_is_pad.shape[1] != action_horizon:
                raise ValueError(
                    "`sample['action_is_pad']` shape mismatch: "
                    f"got {tuple(action_is_pad.shape)} vs expected ({batch_size}, {action_horizon})"
                )

        image_is_pad = sample.get("image_is_pad", None)
        if image_is_pad is not None:
            if image_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['image_is_pad']` must be 2D [B, T], got shape {tuple(image_is_pad.shape)}"
                )
            if image_is_pad.shape[0] != batch_size or image_is_pad.shape[1] != num_frames:
                raise ValueError(
                    "`sample['image_is_pad']` shape mismatch: "
                    f"got {tuple(image_is_pad.shape)} vs expected ({batch_size}, {num_frames})"
                )

        input_video = video.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        input_latents = self._encode_video_latents(input_video, tiled=tiled)

        first_frame_latents = None
        fuse_flag = False
        if getattr(self.video_expert, "fuse_vae_embedding_in_latents", False):
            first_frame_latents = input_latents[:, :, 0:1]
            fuse_flag = True

        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if self.proprio_encoder is not None:
            if proprio is None:
                raise ValueError("`sample['proprio']` is required when `proprio_dim` is enabled.")
            if proprio.ndim != 3:
                raise ValueError(f"`sample['proprio']` must be 3D [B, T, d], got shape {tuple(proprio.shape)}")
            if proprio.shape[2] != self.proprio_dim:
                raise ValueError(
                    f"`sample['proprio']` last dim must be {self.proprio_dim}, got {proprio.shape[2]}"
                )
            proprio = proprio[:, 0, :]
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio.to(device=self.device, dtype=self.torch_dtype),
            )
        action = action.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)

        if action_is_pad is not None:
            action_is_pad = action_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if image_is_pad is not None:
            image_is_pad = image_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)

        tactile_latents = None
        first_tactile_frame_latents = None
        fuse_tactile_flag = False
        tactile_is_pad = None
        if self.tactile_expert is not None:
            if self.tactile_vae is None or self.tactile_latent_proj is None:
                raise RuntimeError(
                    "Tactile expert requires `tactile_vae` and `tactile_latent_proj`; "
                    "set `tactile_vae_ckpt` / `tactile_latent_adapter` in model config."
                )
            if "tactile_deform_volume" not in sample:
                raise ValueError(
                    "When `tactile_expert` is set, `sample['tactile_deform_volume']` "
                    "[B,6,T,36,20] is required (see RobotVideoDataset + `shape_meta.tactile_deform`)."
                )
            vol = sample["tactile_deform_volume"]
            if vol.ndim != 5:
                raise ValueError(
                    f"`tactile_deform_volume` must be 5D [B,6,T,36,20], got {tuple(vol.shape)}"
                )
            if vol.shape[1] != 6:
                raise ValueError(
                    f"`tactile_deform_volume` must have 6 channels (two 3ch deform fields), got C={vol.shape[1]}"
                )
            _, _, tac_frames, tac_h, tac_w = vol.shape
            if tac_frames != num_frames:
                raise ValueError(
                    "`tactile_deform_volume` T must match wrist `video` T: "
                    f"got tactile T={tac_frames}, video T={num_frames}"
                )
            if tac_h != 36 or tac_w != 20:
                raise ValueError(
                    f"`tactile_deform_volume` spatial size must be 36×20 for the bundled TactileVAE, "
                    f"got H={tac_h}, W={tac_w}"
                )
            if int(tac_frames) < 2:
                raise ValueError(
                    "tactile_deform_encode_mode='split_f0_f18' requires tactile_deform_volume T>=2 "
                    f"(frame0 + frames 1..T-1), got T={int(tac_frames)}."
                )
            vol_phy = vol.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            with torch.no_grad():
                tactile_latents, _ = self._encode_tac_deform_volume_to_latents48(
                    vol_phy, num_video_frames=None
                )
            if getattr(self.tactile_expert, "fuse_vae_embedding_in_latents", False):
                first_tactile_frame_latents = tactile_latents[:, :, 0:1]
                fuse_tactile_flag = True
            tactile_is_pad = sample.get("tactile_is_pad", None)
            if tactile_is_pad is not None:
                if tactile_is_pad.ndim != 2:
                    raise ValueError(
                        f"`sample['tactile_is_pad']` must be 2D [B, T], got shape {tuple(tactile_is_pad.shape)}"
                    )
                if tactile_is_pad.shape[0] != batch_size or tactile_is_pad.shape[1] != num_frames:
                    raise ValueError(
                        "`tactile_is_pad` shape mismatch: "
                        f"got {tuple(tactile_is_pad.shape)} vs expected ({batch_size}, {num_frames})"
                    )
                tactile_is_pad = tactile_is_pad.to(
                    device=self.device, dtype=torch.bool, non_blocking=True
                )

        return {
            "context": context,
            "context_mask": context_mask,
            "input_latents": input_latents,
            "first_frame_latents": first_frame_latents,
            "fuse_vae_embedding_in_latents": fuse_flag,
            "action": action,
            "action_is_pad": action_is_pad,
            "image_is_pad": image_is_pad,
            "tactile_latents": tactile_latents,
            "first_tactile_frame_latents": first_tactile_frame_latents,
            "fuse_tactile_vae_embedding_in_latents": fuse_tactile_flag,
            "tactile_is_pad": tactile_is_pad,
        }

    @torch.no_grad()
    def _pinv_proj_lat48_to_z16(self, lat48: torch.Tensor) -> torch.Tensor:
        """Invert ``Conv3d(16→48, 1×1×1)`` along channel axis (Moore–Penrose), per voxel."""
        lin = self.tactile_latent_proj
        if lin is None:
            raise RuntimeError("tactile_latent_proj is missing.")
        W = lin.weight.reshape(lin.out_channels, lin.in_channels).float()
        Wp = torch.linalg.pinv(W)
        bias = lin.bias
        b, c48, t, h, w = lat48.shape
        x = (lat48 - bias.view(1, -1, 1, 1, 1)).float().permute(0, 2, 3, 4, 1).reshape(-1, c48)
        z = (x @ Wp.to(device=x.device, dtype=torch.float32).T).reshape(b, t, h, w, lin.in_channels)
        z = z.permute(0, 4, 1, 2, 3).contiguous().to(dtype=lat48.dtype)
        return z

    @torch.no_grad()
    def _encode_tac_deform_volume_to_latents48(
        self,
        vol: torch.Tensor,
        *,
        num_video_frames: Optional[int] = None,
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        """Physical ``vol`` [B,6,T,36,20] → latents48 [B,48,T',H',W'], plus ``(zh,zw)`` from first encode chunk.

        ``num_video_frames`` is required only for ``split_f0_f18`` when ``T==1`` (zero-filled tail sizing).
        """
        if self.tactile_vae is None or self.tactile_latent_proj is None:
            raise RuntimeError("tactile_vae / tactile_latent_proj required for tac_deform encode.")
        vol = vol.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        vol_n = self.normalize_tac_deform_volume_for_vae(vol)
        return self._encode_tac_deform_split_from_normalized(vol_n, num_video_frames=num_video_frames)

    @torch.no_grad()
    def _decode_tac_lat48_timechunk_to_deform_volume(
        self, lat48: torch.Tensor, z_hw: tuple[int, int]
    ) -> torch.Tensor:
        """One contiguous lat48 time span → physical volume (unnormalized), no wrist temporal align."""
        zh, zw = int(z_hw[0]), int(z_hw[1])
        z = self._pinv_proj_lat48_to_z16(lat48)
        layout = str(self.tactile_vae_latent_layout).strip().lower()
        if layout == "pad10x6":
            z = z[..., :zh, :zw]
        elif layout in ("none", ""):
            if int(z.shape[-2]) != zh or int(z.shape[-1]) != zw:
                logger.warning(
                    "tac_deform decode: z spatial %s differs from pre-layout (%s,%s); decode may be biased.",
                    tuple(z.shape),
                    zh,
                    zw,
                )
        elif layout == "crop8x4":
            raise NotImplementedError("tac_deform decode for tactile_vae_latent_layout=crop8x4 is not implemented.")
        else:
            raise NotImplementedError(f"tac_deform decode unsupported layout {layout!r}")
        vol = self.tactile_vae.decode(z)
        return self.unnormalize_tac_deform_volume(vol)

    @torch.no_grad()
    def _decode_tac_latents48_to_deform_volume(
        self,
        lat48: torch.Tensor,
        z_hw: tuple[int, int],
        *,
        target_pixel_t: int,
    ) -> torch.Tensor:
        """DiT tactile latents → ``[B,6,T,36,20]`` (pinv proj, undo layout pad, ``TactileVAE.decode``).

        ``TemporalTactileVAE`` decode time length is **4× latent T** (two ×2 temporal upsamples),
        which is not always equal to wrist ``T`` for the same Wan latent depth; see
        ``tactile_deform_utils.align_tac_deform_volume_to_video_frames``.
        """
        from vtwam.models.tactile_deform_utils import align_tac_deform_volume_to_video_frames

        self._ensure_tac_split_latent_dims_probed()
        t0 = int(self._tac_split_lat_t_first or 0)
        t1 = int(self._tac_split_lat_t_second or 0)
        if t0 <= 0 or t1 < 0:
            raise RuntimeError("split latent time probe failed (t0/t1).")
        la = lat48[:, :, :t0].contiguous()
        lb = lat48[:, :, t0 : t0 + t1].contiguous()
        va = self._decode_tac_lat48_timechunk_to_deform_volume(la, z_hw)
        vb = self._decode_tac_lat48_timechunk_to_deform_volume(lb, z_hw)
        v0 = va[:, :, 0:1, :, :].contiguous()
        tail_pix = max(1, int(target_pixel_t) - 1)
        vb_a = align_tac_deform_volume_to_video_frames(vb, tail_pix)
        v_cat = torch.cat([v0, vb_a], dim=2)
        v_cat = align_tac_deform_volume_to_video_frames(v_cat, int(target_pixel_t))
        return v_cat

    @torch.no_grad()
    def _build_mot_attention_mask(
        self,
        video_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
        tactile_seq_len: Optional[int] = None,
        tactile_tokens_per_frame: Optional[int] = None,
    ) -> torch.Tensor:
        if tactile_seq_len is None:
            total_seq_len = video_seq_len + action_seq_len
            mask = torch.zeros((total_seq_len, total_seq_len), dtype=torch.bool, device=device)

            mask[:video_seq_len, :video_seq_len] = self.video_expert.build_video_to_video_mask(
                video_seq_len=video_seq_len,
                video_tokens_per_frame=video_tokens_per_frame,
                device=device,
            )
            mask[video_seq_len:, video_seq_len:] = True
            first_frame_tokens = min(video_tokens_per_frame, video_seq_len)
            mask[video_seq_len:, :first_frame_tokens] = True
            return mask

        if self.tactile_expert is None:
            raise ValueError("`tactile_seq_len` was set but `tactile_expert` is None.")
        if tactile_tokens_per_frame is None:
            raise ValueError("`tactile_tokens_per_frame` is required when `tactile_seq_len` is set.")
        vv = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )
        tt = self.tactile_expert.build_video_to_video_mask(
            video_seq_len=tactile_seq_len,
            video_tokens_per_frame=tactile_tokens_per_frame,
            device=device,
        )
        return build_mot_attention_mask_three_experts_first_frame_anchor(
            vv,
            tt,
            video_seq_len=video_seq_len,
            tactile_seq_len=tactile_seq_len,
            action_seq_len=action_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            tactile_tokens_per_frame=tactile_tokens_per_frame,
            device=device,
            action_tactile_full=(
                getattr(self, "action_tactile_attn_mode", "first_frame") == "full"
            ),
            video_tactile_attn_mode=str(getattr(self, "video_tactile_attn_mode", "off")),
            video_tactile_window=int(getattr(self, "video_tactile_window", 0)),
            mot_attention_topology=str(getattr(self, "mot_attention_topology", "asymmetric")),
        )

    def _compute_video_loss_per_sample(
        self,
        pred_video: torch.Tensor,
        target_video: torch.Tensor,
        image_is_pad: Optional[torch.Tensor],
        include_initial_video_step: bool,
    ) -> torch.Tensor:
        video_loss_token = F.mse_loss(pred_video.float(), target_video.float(), reduction="none").mean(dim=(1, 3, 4))
        if image_is_pad is None:
            return video_loss_token.mean(dim=1)

        temporal_factor = int(self.vae.temporal_downsample_factor)
        if temporal_factor <= 0:
            raise ValueError(f"`vae.temporal_downsample_factor` must be positive, got {temporal_factor}.")
        if image_is_pad.shape[1] < 1:
            raise ValueError("`image_is_pad` must contain at least one frame.")
        if (image_is_pad.shape[1] - 1) % temporal_factor != 0:
            raise ValueError(
                "Cannot align `image_is_pad` with video latent steps: "
                f"num_frames={image_is_pad.shape[1]}, temporal_downsample_factor={temporal_factor}."
            )

        tail_is_pad = image_is_pad[:, 1:]
        latent_tail_is_pad = tail_is_pad.view(image_is_pad.shape[0], -1, temporal_factor).all(dim=2)
        if include_initial_video_step:
            video_is_pad = torch.cat([image_is_pad[:, :1], latent_tail_is_pad], dim=1)
        else:
            video_is_pad = latent_tail_is_pad

        if video_is_pad.shape[1] != video_loss_token.shape[1]:
            raise ValueError(
                "Video-loss mask shape mismatch: "
                f"mask steps={video_is_pad.shape[1]}, loss steps={video_loss_token.shape[1]}."
            )

        valid = (~video_is_pad).to(device=video_loss_token.device, dtype=video_loss_token.dtype)
        valid_sum = valid.sum(dim=1).clamp(min=1.0)
        return (video_loss_token * valid).sum(dim=1) / valid_sum

    def _aux_loss_global_step(self) -> int:
        """Optimizer-step index for auxiliary-loss warmup (trainer sets `_trainer_global_step`)."""
        if hasattr(self, "_trainer_global_step"):
            return int(self._trainer_global_step)
        return int(getattr(self, "_avtag_global_step", 0))

    def training_loss(self, sample, tiled: bool = False):
        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        batch_size = input_latents.shape[0]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        image_is_pad = inputs["image_is_pad"]
        action_pose = action

        noise_video = torch.randn_like(input_latents)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=input_latents.dtype,
        )
        latents = self.train_video_scheduler.add_noise(input_latents, noise_video, timestep_video)
        target_video = self.train_video_scheduler.training_target(input_latents, noise_video, timestep_video)

        if inputs["first_frame_latents"] is not None:
            latents[:, :, 0:1] = inputs["first_frame_latents"]

        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.train_action_scheduler.training_target(action, noise_action, timestep_action)

        video_pre = self.video_expert.pre_dit(
            x=latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=action_pose,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )

        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        video_tokens = video_pre["tokens"]
        action_tokens = action_pre["tokens"]

        tactile_pre = None
        target_tac = None
        if self.tactile_expert is not None:
            tactile_latents = inputs["tactile_latents"]
            noise_tac = torch.randn_like(tactile_latents)
            tac_noisy = self.train_video_scheduler.add_noise(
                tactile_latents, noise_tac, timestep_video
            )
            target_tac = self.train_video_scheduler.training_target(
                tactile_latents, noise_tac, timestep_video
            )
            if inputs["first_tactile_frame_latents"] is not None:
                tac_noisy[:, :, 0:1] = inputs["first_tactile_frame_latents"]
            tactile_pre = self.tactile_expert.pre_dit(
                x=tac_noisy,
                timestep=timestep_video,
                context=context,
                context_mask=context_mask,
                action=None,
                fuse_vae_embedding_in_latents=inputs["fuse_tactile_vae_embedding_in_latents"],
            )

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_tokens.shape[1],
            action_seq_len=action_tokens.shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_tokens.device,
            tactile_seq_len=None
            if tactile_pre is None
            else int(tactile_pre["tokens"].shape[1]),
            tactile_tokens_per_frame=None
            if tactile_pre is None
            else int(tactile_pre["meta"]["tokens_per_frame"]),
        )
        embeds_all: dict[str, torch.Tensor] = {
            "video": video_tokens,
            "action": action_tokens,
        }
        freqs_all = {
            "video": video_pre["freqs"],
            "action": action_pre["freqs"],
        }
        context_all: dict[str, Optional[dict]] = {
            "video": {
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            "action": {
                "context": action_pre["context"],
                "mask": action_pre["context_mask"],
            },
        }
        t_mod_all = {
            "video": video_pre["t_mod"],
            "action": action_pre["t_mod"],
        }
        if tactile_pre is not None:
            embeds_all["tactile"] = tactile_pre["tokens"]
            freqs_all["tactile"] = tactile_pre["freqs"]
            context_all["tactile"] = {
                "context": tactile_pre["context"],
                "mask": tactile_pre["context_mask"],
            }
            t_mod_all["tactile"] = tactile_pre["t_mod"]

        ava_cfg = getattr(self, "avtag_cfg", None)
        avtag_layers: Optional[set[int]] = None
        if ava_cfg is not None:
            from .avtag_loss import resolve_layer_indices

            avtag_layers = set(
                resolve_layer_indices(ava_cfg.layers, int(self.mot.num_layers))
            )
            self.mot._avtag_epsilon = float(ava_cfg.epsilon)

        tokens_out = self.mot(
            embeds_all=embeds_all,
            attention_mask=attention_mask,
            freqs_all=freqs_all,
            context_all=context_all,
            t_mod_all=t_mod_all,
            action_layer_film=None,
            action_film_layers=None,
            avtag_layers=avtag_layers,
            avtag_stop_env_key_grad=(
                bool(ava_cfg.stop_env_key_grad) if ava_cfg is not None else False
            ),
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)

        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)

        include_initial_video_step = inputs["first_frame_latents"] is None
        if inputs["first_frame_latents"] is not None:
            pred_video = pred_video[:, :, 1:]
            target_video = target_video[:, :, 1:]

        loss_video_per_sample = self._compute_video_loss_per_sample(
            pred_video=pred_video,
            target_video=target_video,
            image_is_pad=image_is_pad,
            include_initial_video_step=include_initial_video_step,
        )
        video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
            loss_video_per_sample.device, dtype=loss_video_per_sample.dtype
        )
        loss_video = (loss_video_per_sample * video_weight).mean()

        action_loss_token = F.mse_loss(pred_action.float(), target_action.float(), reduction="none").mean(dim=2)
        if action_is_pad is not None:
            valid = (~action_is_pad).to(device=action_loss_token.device, dtype=action_loss_token.dtype)
            valid_sum = valid.sum(dim=1).clamp(min=1.0)
            action_loss_per_sample = (action_loss_token * valid).sum(dim=1) / valid_sum
        else:
            action_loss_per_sample = action_loss_token.mean(dim=1)

        action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
            action_loss_per_sample.device, dtype=action_loss_per_sample.dtype
        )
        loss_action = (action_loss_per_sample * action_weight).mean()

        loss_tac = torch.zeros((), device=self.device, dtype=loss_video.dtype)
        if self.tactile_expert is not None:
            assert target_tac is not None and tactile_pre is not None
            pred_tac = self.tactile_expert.post_dit(tokens_out["tactile"], tactile_pre)
            include_initial_tac = inputs["first_tactile_frame_latents"] is None
            if inputs["first_tactile_frame_latents"] is not None:
                pred_tac = pred_tac[:, :, 1:]
                target_tac = target_tac[:, :, 1:]
            loss_tac_per_sample = self._compute_video_loss_per_sample(
                pred_video=pred_tac,
                target_video=target_tac,
                image_is_pad=inputs["tactile_is_pad"],
                include_initial_video_step=include_initial_tac,
            )
            tac_weight = self.train_video_scheduler.training_weight(timestep_video).to(
                loss_tac_per_sample.device, dtype=loss_tac_per_sample.dtype
            )
            loss_tac = (loss_tac_per_sample * tac_weight).mean()

        loss_total = (
            self.loss_lambda_video * loss_video
            + self.loss_lambda_action * loss_action
            + self.loss_lambda_tactile * loss_tac
        )
        loss_dict = {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
            "loss_tactile": self.loss_lambda_tactile * float(loss_tac.detach().item()),
        }

        ava_cfg = getattr(self, "avtag_cfg", None)
        if ava_cfg is not None:
            from .avtag_loss import (
                align_label_to_action_steps,
                compute_avtag_loss,
                effective_avtag_lambda,
            )

            contact_label = sample.get(ava_cfg.label_key, None)
            if contact_label is None:
                raise RuntimeError(
                    "[VTWAM] loss.avtag.enabled=true but the batch has no supervision tensor "
                    f"{ava_cfg.label_key!r}. Add this field in the dataset / collate, or set "
                    "loss.avtag.enabled=false."
                )
            contact_tgt, avt_sup_mask = align_label_to_action_steps(
                contact_label,
                batch_size=batch_size,
                t_action=int(action_pose.shape[1]),
                cfg=ava_cfg,
                device=action_pose.device,
            )
            p_by_layer = getattr(self.mot, "_avtag_cache", {})
            if not p_by_layer:
                raise RuntimeError(
                    "[VTWAM] loss.avtag.enabled=true but MoT produced an empty "
                    "`_avtag_cache`. Check `layers` is valid and that mot.forward "
                    "received `avtag_layers`."
                )
            loss_avtag_raw, avtag_metrics = compute_avtag_loss(
                p_by_layer,
                contact_tgt,
                avt_sup_mask,
                action_is_pad,
                ava_cfg,
            )
            lambda_avtag = effective_avtag_lambda(
                ava_cfg,
                self._aux_loss_global_step(),
            )
            loss_total = loss_total + lambda_avtag * loss_avtag_raw
            loss_dict["loss_avtag"] = lambda_avtag * float(
                loss_avtag_raw.detach().item()
            )
            for k, v in avtag_metrics.items():
                loss_dict[k] = float(v)

        sample_proprio = sample.get("proprio", None)
        proc = self._action_metrics_processor
        if proc is not None and sample_proprio is not None:
            with torch.no_grad():
                pred_x0_norm = flow_match_estimate_x0(
                    noisy_action,
                    pred_action,
                    timestep_action,
                    self.train_action_scheduler.num_train_timesteps,
                )
                gt_action_norm = action.float()
                al1, al2 = physical_action_l1_l2_denorm(
                    proc,
                    pred_x0_norm.float(),
                    gt_action_norm,
                    sample_proprio.float(),
                    action_is_pad,
                )
            loss_dict["action_l1"] = al1
            loss_dict["action_l2"] = al2

        return loss_total, loss_dict

    @torch.no_grad()
    def _predict_joint_noise(
        self,
        latents_video: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        gt_action: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        video_pre = self.video_expert.pre_dit(
            x=latents_video,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=gt_action,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )

        tokens_out = self.mot(
            embeds_all={
                "video": video_pre["tokens"],
                "action": action_pre["tokens"],
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
            action_layer_film=None,
            action_film_layers=None,
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_video, pred_action

    @torch.no_grad()
    def _predict_joint_noise_with_tactile(
        self,
        latents_video: torch.Tensor,
        latents_tactile: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        fuse_tactile_vae_embedding_in_latents: bool,
        gt_action: Optional[torch.Tensor] = None,
        timestep_tactile: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        video_pre = self.video_expert.pre_dit(
            x=latents_video,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=gt_action,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        assert self.tactile_expert is not None
        timestep_tactile_eff = timestep_video if timestep_tactile is None else timestep_tactile
        tactile_pre = self.tactile_expert.pre_dit(
            x=latents_tactile,
            timestep=timestep_tactile_eff,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_tactile_vae_embedding_in_latents,
        )

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
            tactile_seq_len=int(tactile_pre["tokens"].shape[1]),
            tactile_tokens_per_frame=int(tactile_pre["meta"]["tokens_per_frame"]),
        )

        tokens_out = self.mot(
            embeds_all={
                "video": video_pre["tokens"],
                "tactile": tactile_pre["tokens"],
                "action": action_pre["tokens"],
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "tactile": tactile_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "tactile": {
                    "context": tactile_pre["context"],
                    "mask": tactile_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "tactile": tactile_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
            action_layer_film=None,
            action_film_layers=None,
        )

        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        pred_tac = self.tactile_expert.post_dit(tokens_out["tactile"], tactile_pre)
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_video, pred_tac, pred_action

    @torch.no_grad()
    def _predict_action_noise(
        self,
        first_frame_latents: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
    ) -> torch.Tensor:
        timestep_video = torch.zeros_like(timestep_action, dtype=first_frame_latents.dtype, device=self.device)
        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
        )
        tokens_out = self.mot(
            embeds_all={
                "video": video_pre["tokens"],
                "action": action_pre["tokens"],
            },
            attention_mask=attention_mask,
            freqs_all={
                "video": video_pre["freqs"],
                "action": action_pre["freqs"],
            },
            context_all={
                "video": {
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                "action": {
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
            },
            t_mod_all={
                "video": video_pre["t_mod"],
                "action": action_pre["t_mod"],
            },
            action_layer_film=None,
            action_film_layers=None,
        )
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_action

    @torch.no_grad()
    def _predict_action_noise_with_cache(
        self,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
        tactile_kv_cache: Optional[list[dict[str, torch.Tensor]]] = None,
        tactile_seq_len: Optional[int] = None,
    ) -> torch.Tensor:
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        if tactile_kv_cache is None:
            action_tokens = self.mot.forward_action_with_video_cache(
                action_tokens=action_pre["tokens"],
                action_freqs=action_pre["freqs"],
                action_t_mod=action_pre["t_mod"],
                action_context_payload={
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
                action_layer_film=None,
                action_film_layers=None,
            )
        else:
            if tactile_seq_len is None:
                raise ValueError("`tactile_seq_len` is required when `tactile_kv_cache` is set.")
            action_tokens = self.mot.forward_action_with_video_tactile_cache(
                action_tokens=action_pre["tokens"],
                action_freqs=action_pre["freqs"],
                action_t_mod=action_pre["t_mod"],
                action_context_payload={
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
                video_kv_cache=video_kv_cache,
                tactile_kv_cache=tactile_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
                tactile_seq_len=int(tactile_seq_len),
                action_layer_film=None,
                action_film_layers=None,
            )
        return self.action_expert.post_dit(action_tokens, action_pre)

    @torch.no_grad()
    def infer_joint(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_video_frames: int,
        action_horizon: int,
        action: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        test_action_with_infer_action: bool = True,
        input_tactile_deform_volume: Optional[torch.Tensor] = None,
        num_inference_steps_video: Optional[int] = None,
        num_inference_steps_tactile: Optional[int] = None,
        num_inference_steps_action: Optional[int] = None,
        return_latent_outputs: bool = False,
    ) -> dict[str, Any]:
        self.eval()
        use_tactile = self.tactile_expert is not None
        nv = int(num_inference_steps_video if num_inference_steps_video is not None else num_inference_steps)
        nt = int(num_inference_steps_tactile if num_inference_steps_tactile is not None else num_inference_steps)
        na = int(num_inference_steps_action if num_inference_steps_action is not None else num_inference_steps)
        if nv <= 0 or nt <= 0 or na <= 0:
            raise ValueError(
                f"Per-expert inference steps must be positive; got video={nv}, tactile={nt}, action={na}."
            )
        self._enforce_mainline_inference_mode("joint")
        if (
            use_tactile
            and str(getattr(self, "action_tactile_attn_mode", "first_frame")) == "full"
        ):
            logger.info(
                "infer_joint: running with action_tactile_attn_mode='full' "
                "(action Q attends to full tactile sequence under the MoT mask). "
                "Verify the checkpoint was trained with the same setting."
            )
        if use_tactile and test_action_with_infer_action:
            logger.warning(
                "infer_joint: ignoring `test_action_with_infer_action` when `tactile_expert` is set "
                "(no `infer_action` parity check in 3-expert mode)."
            )
            test_action_with_infer_action = False
        if not use_tactile and test_action_with_infer_action:
            if seed is None:
                raise ValueError("`test_action_with_infer_action=True` requires non-null `seed`.")
            action_only_out = self.infer_action(
                prompt=prompt,
                input_image=input_image.clone(),
                action_horizon=action_horizon,
                context=context.clone() if context is not None else None,
                context_mask=context_mask.clone() if context_mask is not None else None,
                num_inference_steps=na,
                sigma_shift=sigma_shift,
                seed=seed,
                rand_device=rand_device,
                tiled=tiled,
                proprio=proprio.clone() if proprio is not None else None,
            )["action"]

        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        checked_h, checked_w, checked_t = self._check_resize_height_width(height, width, num_video_frames)
        if (checked_h, checked_w) != (height, width):
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if checked_t != num_video_frames:
            raise ValueError(
                f"`num_video_frames` must satisfy T % 4 == 1, got {num_video_frames}"
            )
        latent_t = (num_video_frames - 1) // self.vae.temporal_downsample_factor + 1
        tac_z_hw: Optional[tuple[int, int]] = None
        lat_ref_tac: Optional[torch.Tensor] = None
        if use_tactile:
            if input_tactile_deform_volume is None:
                raise ValueError(
                    "`input_tactile_deform_volume` [1,6,T,36,20] is required when `tactile_expert` is set."
                )
            vol = input_tactile_deform_volume
            if vol.ndim == 4:
                vol = vol.unsqueeze(0)
            if vol.ndim != 5 or vol.shape[0] != 1 or vol.shape[1] != 6:
                raise ValueError(
                    f"`input_tactile_deform_volume` must be [1,6,T,36,20] or [6,T,36,20], got {tuple(vol.shape)}"
                )
            tac_in = int(vol.shape[2])
            vol = self._prepare_tac_deform_volume_for_infer_encode(vol, num_video_frames=int(num_video_frames))
            lat_ref_tac, tac_z_hw = self._encode_tac_deform_volume_to_latents48(
                vol,
                num_video_frames=int(num_video_frames) if tac_in == 1 else None,
            )
            lat_ref_tac_T = int(lat_ref_tac.shape[2])
            if lat_ref_tac_T == 1 and int(latent_t) > 1:
                lat_ref_tac = lat_ref_tac.expand(-1, -1, int(latent_t), -1, -1).contiguous()
            elif lat_ref_tac_T != int(latent_t):
                raise ValueError(
                    "tac_deform tactile latent length must be 1 (single-frame) or match wrist latent_t "
                    f"(got tactile T_lat={lat_ref_tac_T}, video latent_t={latent_t})."
                )
        if action is not None:
            if action.ndim == 2:
                action = action.unsqueeze(0)
            if action.ndim != 3 or action.shape[0] != 1 or action.shape[1] != action_horizon:
                raise ValueError(
                    f"`action` must have shape [1, T, a_dim] or [T, a_dim], got {tuple(action.shape)} with action_horizon={action_horizon}"
                )
            action = action.to(device=self.device, dtype=self.torch_dtype)
        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        latent_h = height // self.vae.upsampling_factor
        latent_w = width // self.vae.upsampling_factor

        video_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        action_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_video = torch.randn(
            (1, self.vae.model.z_dim, latent_t, latent_h, latent_w),
            generator=video_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=action_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_first_frame_video_latents(
            input_image=input_image,
            tiled=tiled,
            training=False,
        )
        latents_video[:, :, 0:1] = first_frame_latents.clone()
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        latents_tactile = None
        first_tactile_latents = None
        fuse_tac_flag = False
        if use_tactile:
            tac_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(int(seed) + 7919)
            assert lat_ref_tac is not None
            latents_tactile = torch.randn(
                lat_ref_tac.shape,
                generator=tac_generator,
                device=rand_device,
                dtype=torch.float32,
            ).to(device=self.device, dtype=self.torch_dtype)
            first_tactile_latents = lat_ref_tac[:, :, 0:1].clone()
            latents_tactile[:, :, 0:1] = first_tactile_latents.clone()
            fuse_tac_flag = bool(getattr(self.tactile_expert, "fuse_vae_embedding_in_latents", False))

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

        infer_timesteps_video, infer_deltas_video = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=nv,
            device=self.device,
            dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )
        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=na,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        if use_tactile:
            infer_timesteps_tactile, infer_deltas_tactile = self.infer_video_scheduler.build_inference_schedule(
                num_inference_steps=nt,
                device=self.device,
                dtype=latents_video.dtype,
                shift_override=sigma_shift,
            )
            n_iter = max(nv, nt, na)
            infer_timesteps_video, infer_deltas_video = _pad_flow_match_schedule(
                infer_timesteps_video, infer_deltas_video, n_iter
            )
            infer_timesteps_tactile, infer_deltas_tactile = _pad_flow_match_schedule(
                infer_timesteps_tactile, infer_deltas_tactile, n_iter
            )
            infer_timesteps_action, infer_deltas_action = _pad_flow_match_schedule(
                infer_timesteps_action, infer_deltas_action, n_iter
            )
            assert latents_tactile is not None and first_tactile_latents is not None
            for (
                step_t_video,
                step_delta_video,
                step_t_tac,
                step_delta_tac,
                step_t_action,
                step_delta_action,
            ) in zip(
                infer_timesteps_video,
                infer_deltas_video,
                infer_timesteps_tactile,
                infer_deltas_tactile,
                infer_timesteps_action,
                infer_deltas_action,
            ):
                timestep_video = step_t_video.unsqueeze(0).to(dtype=latents_video.dtype, device=self.device)
                timestep_tactile = step_t_tac.unsqueeze(0).to(dtype=latents_tactile.dtype, device=self.device)
                timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)
                pred_video, pred_tac, pred_action = self._predict_joint_noise_with_tactile(
                    latents_video=latents_video,
                    latents_tactile=latents_tactile,
                    latents_action=latents_action,
                    timestep_video=timestep_video,
                    timestep_action=timestep_action,
                    context=context,
                    context_mask=context_mask,
                    fuse_vae_embedding_in_latents=fuse_flag,
                    fuse_tactile_vae_embedding_in_latents=fuse_tac_flag,
                    gt_action=action,
                    timestep_tactile=timestep_tactile,
                )
                latents_video = self.infer_video_scheduler.step(pred_video, step_delta_video, latents_video)
                latents_tactile = self.infer_video_scheduler.step(pred_tac, step_delta_tac, latents_tactile)
                latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)
                latents_video[:, :, 0:1] = first_frame_latents.clone()
                latents_tactile[:, :, 0:1] = first_tactile_latents.clone()
        else:
            n_iter = max(nv, na)
            infer_timesteps_video, infer_deltas_video = _pad_flow_match_schedule(
                infer_timesteps_video, infer_deltas_video, n_iter
            )
            infer_timesteps_action, infer_deltas_action = _pad_flow_match_schedule(
                infer_timesteps_action, infer_deltas_action, n_iter
            )
            for step_t_video, step_delta_video, step_t_action, step_delta_action in zip(
                infer_timesteps_video,
                infer_deltas_video,
                infer_timesteps_action,
                infer_deltas_action,
            ):
                timestep_video = step_t_video.unsqueeze(0).to(dtype=latents_video.dtype, device=self.device)
                timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)
                pred_video_posi, pred_action_posi = self._predict_joint_noise(
                    latents_video=latents_video,
                    latents_action=latents_action,
                    timestep_video=timestep_video,
                    timestep_action=timestep_action,
                    context=context,
                    context_mask=context_mask,
                    fuse_vae_embedding_in_latents=fuse_flag,
                    gt_action=action,
                )
                pred_video = pred_video_posi
                pred_action = pred_action_posi

                latents_video = self.infer_video_scheduler.step(pred_video, step_delta_video, latents_video)
                latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)
                latents_video[:, :, 0:1] = first_frame_latents.clone()

        action_out = latents_action[0].detach().to(device="cpu", dtype=torch.float32)
        if test_action_with_infer_action:
            if not torch.allclose(action_out, action_only_out, atol=1e-2, rtol=1e-2):
                max_abs_diff = (action_out - action_only_out).abs().max().item()
                logger.warning(
                    f"Action from infer_joint and infer_action differ with max abs diff {max_abs_diff:.6f}. "
                )

        action_payload = self._package_infer_action_output(latents_action[0])

        if return_latent_outputs:
            out_lat: dict[str, Any] = {
                **action_payload,
                "latents_video": latents_video.detach().to(device="cpu", dtype=torch.float32),
            }
            if use_tactile and latents_tactile is not None:
                out_lat["latents_tactile"] = latents_tactile.detach().to(device="cpu", dtype=torch.float32)
            return out_lat

        out: dict[str, Any] = {
            "video": self._decode_latents(latents_video, tiled=tiled),
            **action_payload,
        }
        if use_tactile and latents_tactile is not None:
            if tac_z_hw is None:
                raise RuntimeError("infer_joint: missing tac_z_hw for tac_deform decode.")
            out["tactile_deform_volume"] = self._decode_tac_latents48_to_deform_volume(
                latents_tactile,
                tac_z_hw,
                target_pixel_t=int(num_video_frames),
            )
        return out

    @torch.no_grad()
    def infer_action(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        input_tactile_deform_volume: Optional[torch.Tensor] = None,
        num_video_frames: Optional[int] = None,
    ) -> dict[str, Any]:
        self.eval()
        use_tactile = self.tactile_expert is not None
        at_full = str(getattr(self, "action_tactile_attn_mode", "first_frame")) == "full"
        vt_mode = str(getattr(self, "video_tactile_attn_mode", "off")).strip().lower()
        self._enforce_mainline_inference_mode("action_cached")
        if at_full and use_tactile:
            logger.warning(
                "infer_action: action_tactile_attn_mode='full' — tactile K/V cache "
                "is frozen at t=0 (clean latent), but training T[1..] was noisy. "
                "This causes a distribution mismatch on the AT block. "
                "Consider using infer_visual_cache for better alignment, "
                "where T is jointly denoised and A sees T at the correct noise level."
            )
        if use_tactile:
            if input_tactile_deform_volume is None:
                raise ValueError(
                    "`input_tactile_deform_volume` [1,6,T,36,20] is required when `tactile_expert` is set "
                    "(same as infer_joint)."
                )
        elif input_tactile_deform_volume is not None:
            raise ValueError(
                "`input_tactile_deform_volume` was provided but the model has no `tactile_expert`."
            )
        if vt_mode != "off":
            raise ValueError("VT-WAM paper inference uses video_tactile_attn_mode='off'.")

        if str(getattr(self.video_expert, "video_attention_mask_mode", "")) != "first_frame_causal":
            raise ValueError(
                "`infer_action` requires `video_attention_mask_mode='first_frame_causal'`."
            )

        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_first_frame_video_latents(
            input_image=input_image,
            tiled=tiled,
            training=False,
        )
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        tactile_cache_latents = None
        fuse_tac_flag = False
        tactile_pre = None
        if use_tactile:
            assert input_tactile_deform_volume is not None
            vol = input_tactile_deform_volume
            if vol.ndim == 4:
                vol = vol.unsqueeze(0)
            if vol.ndim != 5 or vol.shape[0] != 1 or vol.shape[1] != 6:
                raise ValueError(
                    f"`input_tactile_deform_volume` must be [1,6,T,36,20] or [6,T,36,20], got {tuple(vol.shape)}"
                )
            if int(vol.shape[-2]) != 36 or int(vol.shape[-1]) != 20:
                raise ValueError(
                    "`input_tactile_deform_volume` spatial size must be 36×20 for the bundled TactileVAE, "
                    f"got H={vol.shape[-2]},W={vol.shape[-1]}"
                )
            tac_in = int(vol.shape[2])
            if tac_in == 1:
                if num_video_frames is None:
                    raise ValueError(
                        "`input_tactile_deform_volume` has T=1; pass `num_video_frames` (same as wrist / "
                        "training video T, e.g. 9). VT-WAM keeps the observed tactile frame as the contact "
                        "anchor and zero-fills the future tactile tail in latent space."
                    )
            elif num_video_frames is not None and tac_in != int(num_video_frames):
                raise ValueError(
                    f"`input_tactile_deform_volume` T={tac_in} does not match num_video_frames={int(num_video_frames)}."
                )
            nv_eff = int(num_video_frames) if num_video_frames is not None else tac_in
            vol = self._prepare_tac_deform_volume_for_infer_encode(vol, num_video_frames=nv_eff)
            lat_ref_tac, _tac_z_hw = self._encode_tac_deform_volume_to_latents48(
                vol,
                num_video_frames=int(num_video_frames) if tac_in == 1 else None,
            )
            if at_full:
                tactile_cache_latents = lat_ref_tac.clone()
            else:
                tactile_cache_latents = lat_ref_tac[:, :, 0:1].clone()
            fuse_tac_flag = bool(getattr(self.tactile_expert, "fuse_vae_embedding_in_latents", False))

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

        timestep_video = torch.zeros(
            (first_frame_latents.shape[0],),
            dtype=first_frame_latents.dtype,
            device=self.device,
        )

        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_flag,
        )
        video_seq_len = int(video_pre["tokens"].shape[1])
        tactile_kv_cache: Optional[list[dict[str, torch.Tensor]]] = None
        tactile_seq_len_opt: Optional[int] = None
        if use_tactile:
            assert self.tactile_expert is not None and tactile_cache_latents is not None
            tactile_pre = self.tactile_expert.pre_dit(
                x=tactile_cache_latents,
                timestep=timestep_video,
                context=context,
                context_mask=context_mask,
                action=None,
                fuse_vae_embedding_in_latents=fuse_tac_flag,
            )
            tactile_seq_len_opt = int(tactile_pre["tokens"].shape[1])
            attention_mask = self._build_mot_attention_mask(
                video_seq_len=video_seq_len,
                action_seq_len=latents_action.shape[1],
                video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
                device=video_pre["tokens"].device,
                tactile_seq_len=tactile_seq_len_opt,
                tactile_tokens_per_frame=int(tactile_pre["meta"]["tokens_per_frame"]),
            )
        else:
            attention_mask = self._build_mot_attention_mask(
                video_seq_len=video_seq_len,
                action_seq_len=latents_action.shape[1],
                video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
                device=video_pre["tokens"].device,
            )

        video_kv_cache = self.mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload={
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
        )
        if use_tactile:
            assert tactile_pre is not None and tactile_seq_len_opt is not None
            tactile_kv_cache = self.mot.prefill_tactile_cache_with_video_kv(
                tactile_tokens=tactile_pre["tokens"],
                tactile_freqs=tactile_pre["freqs"],
                tactile_t_mod=tactile_pre["t_mod"],
                tactile_context_payload={
                    "context": tactile_pre["context"],
                    "mask": tactile_pre["context_mask"],
                },
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
                tactile_seq_len=tactile_seq_len_opt,
            )

        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for step_t_action, step_delta_action in zip(infer_timesteps_action, infer_deltas_action):
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)

            pred_action_posi = self._predict_action_noise_with_cache(
                latents_action=latents_action,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
                tactile_kv_cache=tactile_kv_cache,
                tactile_seq_len=tactile_seq_len_opt,
            )
            pred_action = pred_action_posi

            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)

        out = self._package_infer_action_output(latents_action[0])
        return out

    @torch.no_grad()
    def infer_visual_cache(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_video_frames: int,
        action_horizon: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        input_tactile_deform_volume: Optional[torch.Tensor] = None,
        num_inference_steps_tactile: Optional[int] = None,
        num_inference_steps_action: Optional[int] = None,
    ) -> dict[str, Any]:
        """Robot-control inference with a cached first-frame visual anchor.

        Jointly denoises tactile and action while skipping future visual denoising.
        Video branch: encode the current first frame once, prefill video K/V cache,
        then keep video tokens frozen. Tactile and action latents are denoised step
        by step through Asymmetric MoT Attention.

        Requires a 3-expert model (``tactile_expert`` is not None).
        """
        self.eval()
        if self.tactile_expert is None:
            raise ValueError(
                "`infer_visual_cache` requires a 3-expert model with `tactile_expert`; "
                "this checkpoint has only video+action experts."
            )
        at_full = str(getattr(self, "action_tactile_attn_mode", "first_frame")) == "full"
        self._enforce_mainline_inference_mode("visual_cache")
        logger.info(
            "infer_visual_cache: action_tactile_attn_mode=%s",
            "full" if at_full else "first_frame",
        )
        nt = int(num_inference_steps_tactile if num_inference_steps_tactile is not None else num_inference_steps)
        na = int(num_inference_steps_action if num_inference_steps_action is not None else num_inference_steps)
        if nt <= 0 or na <= 0:
            raise ValueError(
                f"`infer_visual_cache` expects positive step counts; got tactile={nt}, action={na}."
            )

        if input_tactile_deform_volume is None:
            raise ValueError(
                "`input_tactile_deform_volume` [1,6,T,36,20] is required when "
                "`tactile_expert` is set (same as infer_joint)."
            )

        if str(getattr(self.video_expert, "video_attention_mask_mode", "")) != "first_frame_causal":
            raise ValueError(
                "`infer_visual_cache` requires `video_attention_mask_mode='first_frame_causal'`."
            )

        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        checked_h, checked_w, checked_t = self._check_resize_height_width(height, width, num_video_frames)
        if (checked_h, checked_w) != (height, width):
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if checked_t != num_video_frames:
            raise ValueError(
                f"`num_video_frames` must satisfy T % 4 == 1, got {num_video_frames}"
            )
        latent_t = (num_video_frames - 1) // self.vae.temporal_downsample_factor + 1
        latent_h = height // self.vae.upsampling_factor
        latent_w = width // self.vae.upsampling_factor

        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_first_frame_video_latents(
            input_image=input_image,
            tiled=tiled,
            training=False,
        )
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        assert input_tactile_deform_volume is not None
        vol = input_tactile_deform_volume
        if vol.ndim == 4:
            vol = vol.unsqueeze(0)
        if vol.ndim != 5 or vol.shape[0] != 1 or vol.shape[1] != 6:
            raise ValueError(
                f"`input_tactile_deform_volume` must be [1,6,T,36,20] or [6,T,36,20], got {tuple(vol.shape)}"
            )
        tac_in = int(vol.shape[2])
        vol = self._prepare_tac_deform_volume_for_infer_encode(vol, num_video_frames=int(num_video_frames))
        lat_ref_tac, tac_z_hw = self._encode_tac_deform_volume_to_latents48(
            vol,
            num_video_frames=int(num_video_frames) if tac_in == 1 else None,
        )
        lat_ref_tac_T = int(lat_ref_tac.shape[2])
        if lat_ref_tac_T == 1 and int(latent_t) > 1:
            lat_ref_tac = lat_ref_tac.expand(-1, -1, int(latent_t), -1, -1).contiguous()
        elif lat_ref_tac_T != int(latent_t):
            raise ValueError(
                "tac_deform tactile latent length must be 1 (single-frame) or match wrist latent_t "
                f"(got tactile T_lat={lat_ref_tac_T}, video latent_t={latent_t})."
            )
        action_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        tac_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(int(seed) + 7919)

        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=action_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        fuse_tac_flag = bool(getattr(self.tactile_expert, "fuse_vae_embedding_in_latents", False))
        assert lat_ref_tac is not None
        latents_tactile = torch.randn(
            lat_ref_tac.shape,
            generator=tac_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        first_tactile_latents = lat_ref_tac[:, :, 0:1].clone()
        latents_tactile[:, :, 0:1] = first_tactile_latents.clone()

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")
        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

        timestep_video_zero = torch.zeros(
            (first_frame_latents.shape[0],),
            dtype=first_frame_latents.dtype,
            device=self.device,
        )

        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video_zero,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_flag,
        )
        video_seq_len = int(video_pre["tokens"].shape[1])

        tactile_pre_probe = self.tactile_expert.pre_dit(
            x=latents_tactile,
            timestep=timestep_video_zero,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_tac_flag,
        )
        action_pre_probe = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_video_zero,
            context=context,
            context_mask=context_mask,
        )
        tactile_seq_len = int(tactile_pre_probe["tokens"].shape[1])
        action_seq_len = int(action_pre_probe["tokens"].shape[1])
        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_seq_len,
            action_seq_len=action_seq_len,
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
            tactile_seq_len=tactile_seq_len,
            tactile_tokens_per_frame=int(tactile_pre_probe["meta"]["tokens_per_frame"]),
        )

        video_kv_cache = self.mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload={
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
        )

        infer_timesteps_tac, infer_deltas_tac = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=nt,
            device=self.device,
            dtype=latents_tactile.dtype,
            shift_override=sigma_shift,
        )
        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=na,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        n_iter = max(nt, na)
        infer_timesteps_tac, infer_deltas_tac = _pad_flow_match_schedule(
            infer_timesteps_tac, infer_deltas_tac, n_iter
        )
        infer_timesteps_action, infer_deltas_action = _pad_flow_match_schedule(
            infer_timesteps_action, infer_deltas_action, n_iter
        )

        for step_t_video, step_delta_video, step_t_action, step_delta_action in zip(
            infer_timesteps_tac,
            infer_deltas_tac,
            infer_timesteps_action,
            infer_deltas_action,
        ):
            timestep_video = step_t_video.unsqueeze(0).to(dtype=latents_tactile.dtype, device=self.device)
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)

            tactile_pre = self.tactile_expert.pre_dit(
                x=latents_tactile,
                timestep=timestep_video,
                context=context,
                context_mask=context_mask,
                action=None,
                fuse_vae_embedding_in_latents=fuse_tac_flag,
            )
            action_pre = self.action_expert.pre_dit(
                action_tokens=latents_action,
                timestep=timestep_action,
                context=context,
                context_mask=context_mask,
            )

            tac_out, act_out = self.mot.forward_tactile_action_with_video_cache(
                tactile_tokens=tactile_pre["tokens"],
                tactile_freqs=tactile_pre["freqs"],
                tactile_t_mod=tactile_pre["t_mod"],
                tactile_context_payload={
                    "context": tactile_pre["context"],
                    "mask": tactile_pre["context_mask"],
                },
                action_tokens=action_pre["tokens"],
                action_freqs=action_pre["freqs"],
                action_t_mod=action_pre["t_mod"],
                action_context_payload={
                    "context": action_pre["context"],
                    "mask": action_pre["context_mask"],
                },
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
                tactile_seq_len=tactile_seq_len,
                action_layer_film=None,
                action_film_layers=None,
            )

            pred_tac = self.tactile_expert.post_dit(tac_out, tactile_pre)
            pred_action = self.action_expert.post_dit(act_out, action_pre)

            latents_tactile = self.infer_video_scheduler.step(pred_tac, step_delta_video, latents_tactile)
            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)
            latents_tactile[:, :, 0:1] = first_tactile_latents.clone()

        out: dict[str, Any] = dict(self._package_infer_action_output(latents_action[0]))
        if tac_z_hw is None:
            raise RuntimeError("infer_visual_cache: missing tac_z_hw for tac_deform decode.")
        out["tactile_deform_volume"] = self._decode_tac_latents48_to_deform_volume(
            latents_tactile,
            tac_z_hw,
            target_pixel_t=int(num_video_frames),
        )
        return out

    @torch.no_grad()
    def infer(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_frames: int,
        action: Optional[torch.Tensor] = None,
        action_horizon: Optional[int] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 5.0,
        action_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        input_tactile_deform_volume: Optional[torch.Tensor] = None,
        return_latent_outputs: bool = False,
    ):
        return self.infer_joint(
            prompt=prompt,
            input_image=input_image,
            num_video_frames=num_frames,
            action_horizon=action_horizon,
            action=action,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            negative_prompt=negative_prompt,
            text_cfg_scale=text_cfg_scale,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            tiled=tiled,
            input_tactile_deform_volume=input_tactile_deform_volume,
            return_latent_outputs=return_latent_outputs,
        )

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = {
            "mot": self.mot.state_dict(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
        }
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None):
        payload = torch.load(path, map_location=self.device)
        if "mot" in payload:
            self.mot.load_state_dict(payload["mot"], strict=False)
        elif "dit" in payload:
            logger.warning("Loading `dit` checkpoint field into video expert only.")
            self.video_expert.load_state_dict(payload["dit"], strict=False)
        else:
            raise ValueError(f"Checkpoint missing both `mot` and `dit` keys: {path}")
        if self.proprio_encoder is not None:
            if "proprio_encoder" in payload:
                self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
            else:
                logger.warning("Checkpoint has no `proprio_encoder` weights; keeping current `proprio_encoder` params.")
        elif "proprio_encoder" in payload:
            logger.warning("Checkpoint contains `proprio_encoder` weights but current model has `proprio_dim=None`; ignoring.")

        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload

    def forward(self, *args, **kwargs):
        return self.training_loss(*args, **kwargs)
