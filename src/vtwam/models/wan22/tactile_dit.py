from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
from einops import rearrange

from vtwam.utils.logging_config import get_logger

from .action_dit import ActionDiT
from .helpers.gradient import gradient_checkpoint_forward
from .wan_video_dit import (
    DiTBlock,
    WanVideoDiT,
    sinusoidal_embedding_1d,
    precompute_freqs_cis,
)

logger = get_logger(__name__)


class TactileDiT(nn.Module):
    def __init__(
        self,
        *,
        video_hidden_dim: int,
        tactile_hidden_dim: int,
        patch_size: tuple[int, int, int],
        out_dim: int,
        text_dim: int,
        freq_dim: int,
        ffn_dim: int,
        eps: float,
        num_heads: int,
        attn_head_dim: int,
        num_layers: int,
        video_attention_mask_mode: str,
        use_gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.video_hidden_dim = int(video_hidden_dim)
        self.tactile_hidden_dim = int(tactile_hidden_dim)
        self.patch_size = patch_size
        self.out_dim = int(out_dim)
        self.text_dim = int(text_dim)
        self.freq_dim = int(freq_dim)
        self.ffn_dim = int(ffn_dim)
        self.eps = float(eps)
        self.num_heads = int(num_heads)
        self.attn_head_dim = int(attn_head_dim)
        self.video_attention_mask_mode = str(video_attention_mask_mode)
        self.use_gradient_checkpointing = bool(use_gradient_checkpointing)

        self.seperated_timestep = True
        self.fuse_vae_embedding_in_latents = True
        self.action_conditioned = False

        self.proj_down = nn.Linear(self.video_hidden_dim, self.tactile_hidden_dim)
        self.proj_up = nn.Linear(self.tactile_hidden_dim, self.video_hidden_dim)

        self.text_embedding = nn.Sequential(
            nn.Linear(self.text_dim, self.tactile_hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.tactile_hidden_dim, self.tactile_hidden_dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(self.freq_dim, self.tactile_hidden_dim),
            nn.SiLU(),
            nn.Linear(self.tactile_hidden_dim, self.tactile_hidden_dim),
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.tactile_hidden_dim, self.tactile_hidden_dim * 6),
        )
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    hidden_dim=self.tactile_hidden_dim,
                    attn_head_dim=self.attn_head_dim,
                    num_heads=self.num_heads,
                    ffn_dim=self.ffn_dim,
                    eps=self.eps,
                )
                for _ in range(int(num_layers))
            ]
        )
        self.register_buffer(
            "freqs",
            precompute_freqs_cis(self.attn_head_dim, end=1024),
            persistent=True,
        )

    @property
    def hidden_dim(self) -> int:
        return self.tactile_hidden_dim

    @classmethod
    def from_video_action_experts(
        cls,
        tac_cfg: dict[str, Any],
        video_expert: WanVideoDiT,
        action_expert: ActionDiT,
        *,
        device: str,
        torch_dtype: torch.dtype,
    ) -> "TactileDiT":
        vh = int(video_expert.hidden_dim)
        trunk_h = int(tac_cfg.get("tactile_hidden_dim", tac_cfg.get("hidden_dim", 1024)))
        ah = int(action_expert.hidden_dim)
        if trunk_h != ah:
            raise ValueError(
                f"TactileDiT hidden_dim must match ActionDiT hidden_dim for the paper model, got {trunk_h} vs {ah}."
            )

        cfg_h = tac_cfg.get("hidden_dim")
        if cfg_h is not None and int(cfg_h) != vh and int(cfg_h) != trunk_h:
            logger.warning(
                "tactile_dit_config.hidden_dim=%s differs from video expert (%s) or trunk (%s); "
                "stem follows video, trunk follows action width.",
                cfg_h,
                vh,
                trunk_h,
            )

        patch_size = tuple(tac_cfg.get("patch_size", getattr(video_expert, "patch_size")))
        ph, pw, pd = (int(patch_size[0]), int(patch_size[1]), int(patch_size[2]))
        out_dim = tac_cfg.get("out_dim")
        if out_dim is None:
            out_dim = int(video_expert.head.head.out_features // (ph * pw * pd))
        else:
            out_dim = int(out_dim)

        text_dim = int(tac_cfg.get("text_dim", video_expert.text_embedding[0].in_features))
        freq_dim = int(tac_cfg.get("freq_dim", video_expert.freq_dim))
        ffn_dim = int(tac_cfg.get("ffn_dim", action_expert.ffn_dim))
        eps = float(tac_cfg.get("eps", 1e-6))
        num_heads = int(tac_cfg.get("num_heads", video_expert.num_heads))
        attn_head_dim = int(tac_cfg.get("attn_head_dim", video_expert.attn_head_dim))
        num_layers = int(tac_cfg.get("num_layers", len(video_expert.blocks)))

        inst = cls(
            video_hidden_dim=vh,
            tactile_hidden_dim=trunk_h,
            patch_size=patch_size,
            out_dim=out_dim,
            text_dim=text_dim,
            freq_dim=freq_dim,
            ffn_dim=ffn_dim,
            eps=eps,
            num_heads=num_heads,
            attn_head_dim=attn_head_dim,
            num_layers=num_layers,
            video_attention_mask_mode=str(tac_cfg.get("video_attention_mask_mode", "first_frame_causal")),
            use_gradient_checkpointing=bool(tac_cfg.get("use_gradient_checkpointing", False)),
        )

        def _clone(m: nn.Module) -> nn.Module:
            return copy.deepcopy(m).to(device=device, dtype=torch_dtype)

        inst.patch_embedding = _clone(video_expert.patch_embedding)
        inst.head = _clone(video_expert.head)
        inst.wan_time_embedding = _clone(video_expert.time_embedding)

        inst.proj_down = inst.proj_down.to(device=device, dtype=torch_dtype)
        inst.proj_up = inst.proj_up.to(device=device, dtype=torch_dtype)
        nn.init.xavier_uniform_(inst.proj_down.weight)
        nn.init.zeros_(inst.proj_down.bias)
        nn.init.xavier_uniform_(inst.proj_up.weight)
        nn.init.zeros_(inst.proj_up.bias)

        inst.text_embedding = _clone(action_expert.text_embedding)
        inst.time_embedding = _clone(action_expert.time_embedding)
        inst.time_projection = _clone(action_expert.time_projection)
        inst.blocks = _clone(action_expert.blocks)
        inst.register_buffer(
            "freqs",
            action_expert.freqs.detach().clone().to(device=device, dtype=torch_dtype),
            persistent=True,
        )
        logger.info(
            "TactileDiT: Wan stem (deepcopy video); trunk (deepcopy action_expert backbone modules); "
            "bridge Xavier; video_hidden=%s tactile_hidden=%s.",
            vh,
            trunk_h,
        )
        inst.to(device=device, dtype=torch_dtype)
        return inst

    def unpatchify(self, x: torch.Tensor, grid_size: tuple[int, int, int]) -> torch.Tensor:
        f, h, w = grid_size
        return rearrange(
            x,
            "b (f h w) (x y z c) -> b c (f x) (h y) (w z)",
            f=f,
            h=h,
            w=w,
            x=self.patch_size[0],
            y=self.patch_size[1],
            z=self.patch_size[2],
        )

    def patchify(self, x: torch.Tensor, control_camera_latents_input: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.patch_embedding(x)
        if getattr(self, "control_adapter", None) is not None and control_camera_latents_input is not None:
            y_camera = self.control_adapter(control_camera_latents_input)
            x = [u + v for u, v in zip(x, y_camera)]
            x = x[0].unsqueeze(0)
        return x

    def build_video_to_video_mask(
        self,
        video_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
    ) -> torch.Tensor:
        if video_seq_len <= 0:
            raise ValueError(f"`video_seq_len` must be positive, got {video_seq_len}")
        if video_tokens_per_frame <= 0:
            raise ValueError(f"`video_tokens_per_frame` must be positive, got {video_tokens_per_frame}")

        if self.video_attention_mask_mode == "bidirectional":
            return torch.ones((video_seq_len, video_seq_len), dtype=torch.bool, device=device)

        if self.video_attention_mask_mode == "per_frame_causal":
            if video_seq_len % video_tokens_per_frame != 0:
                raise ValueError(
                    "`video_seq_len` must be divisible by `video_tokens_per_frame` in `per_frame_causal` mode, "
                    f"got {video_seq_len} and {video_tokens_per_frame}"
                )
            num_video_frames = video_seq_len // video_tokens_per_frame
            frame_causal = torch.tril(
                torch.ones((num_video_frames, num_video_frames), dtype=torch.bool, device=device)
            )
            return frame_causal.repeat_interleave(video_tokens_per_frame, dim=0).repeat_interleave(
                video_tokens_per_frame, dim=1
            )

        if self.video_attention_mask_mode == "first_frame_causal":
            video_mask = torch.ones((video_seq_len, video_seq_len), dtype=torch.bool, device=device)
            first_frame_tokens = min(video_tokens_per_frame, video_seq_len)
            video_mask[:first_frame_tokens, first_frame_tokens:] = False
            return video_mask

        raise ValueError(f"Unsupported video attention mask mode: {self.video_attention_mask_mode}")

    def _validate_forward_inputs(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor],
        action: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return WanVideoDiT._validate_forward_inputs(self, x, timestep, context, context_mask, action)

    def pre_dit(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        action: Optional[torch.Tensor] = None,
        fuse_vae_embedding_in_latents: bool = False,
        control_camera_latents_input: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        x, timestep, context_mask = self._validate_forward_inputs(
            x=x,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
            action=action,
        )

        batch_size = x.shape[0]
        patch_h = int(self.patch_size[1])
        patch_w = int(self.patch_size[2])
        if x.shape[3] % patch_h != 0 or x.shape[4] % patch_w != 0:
            raise ValueError(
                "Latent spatial shape must be divisible by DiT patch size, "
                f"got HxW=({x.shape[3]}, {x.shape[4]}), patch=({patch_h}, {patch_w})"
            )
        tokens_per_frame = (x.shape[3] // patch_h) * (x.shape[4] // patch_w)

        if not (self.seperated_timestep and fuse_vae_embedding_in_latents):
            raise NotImplementedError(
                "TactileDiT only supports seperated_timestep + fuse_vae_embedding_in_latents."
            )

        token_timesteps = torch.ones(
            (batch_size, x.shape[2], tokens_per_frame),
            dtype=timestep.dtype,
            device=timestep.device,
        ) * timestep.view(batch_size, 1, 1)
        token_timesteps[:, 0, :] = 0
        token_timesteps = token_timesteps.reshape(batch_size, -1)
        token_t_emb = sinusoidal_embedding_1d(self.freq_dim, token_timesteps.reshape(-1))

        t_wan = self.wan_time_embedding(token_t_emb).reshape(batch_size, -1, self.video_hidden_dim)

        t_tac = self.time_embedding(token_t_emb).reshape(batch_size, -1, self.tactile_hidden_dim)
        t_mod = self.time_projection(t_tac).unflatten(2, (6, self.tactile_hidden_dim))

        x = self.patchify(x, control_camera_latents_input=control_camera_latents_input)
        f, h, w = x.shape[2:]
        context_emb = self.text_embedding(context)

        if self.action_conditioned and action is not None:
            raise NotImplementedError("TactileDiT does not support action_conditioned tactile yet.")

        context_mask_exp = context_mask.unsqueeze(1).expand(-1, f * h * w, -1)

        x_tokens_v = rearrange(x, "b c f h w -> b (f h w) c").contiguous()
        tokens = self.proj_down(x_tokens_v)

        seq_len = int(tokens.shape[1])
        if seq_len > self.freqs.shape[0]:
            raise ValueError(
                f"Tactile token length {seq_len} exceeds RoPE cache {self.freqs.shape[0]}; "
                "increase RoPE length or shorten the tactile sequence."
            )
        freqs = self.freqs[:seq_len].view(seq_len, 1, -1).to(device=tokens.device)

        return {
            "tokens": tokens,
            "freqs": freqs,
            "t": t_wan,
            "t_mod": t_mod,
            "context": context_emb,
            "context_mask": context_mask_exp,
            "meta": {
                "grid_size": (f, h, w),
                "tokens_per_frame": tokens_per_frame,
                "batch_size": batch_size,
            },
        }

    def post_dit(self, x_tokens: torch.Tensor, pre_state: Dict[str, Any]) -> torch.Tensor:
        grid = pre_state["meta"]["grid_size"]
        f, h, w = int(grid[0]), int(grid[1]), int(grid[2])
        x_v = self.proj_up(x_tokens)
        x = self.head(x_v, pre_state["t"])
        return self.unpatchify(x, (f, h, w))

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        action: Optional[torch.Tensor] = None,
        fuse_vae_embedding_in_latents: bool = False,
        control_camera_latents_input: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pre_state = self.pre_dit(
            x=x,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
            action=action,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
            control_camera_latents_input=control_camera_latents_input,
        )
        x_tokens = pre_state["tokens"]
        context_emb = pre_state["context"]
        t_mod = pre_state["t_mod"]
        freqs = pre_state["freqs"]
        context_mask_attn = pre_state["context_mask"]

        for block in self.blocks:
            if self.use_gradient_checkpointing:
                x_tokens = gradient_checkpoint_forward(
                    block,
                    self.use_gradient_checkpointing,
                    x_tokens,
                    context_emb,
                    t_mod,
                    freqs,
                    context_mask=context_mask_attn,
                )
            else:
                x_tokens = block(
                    x_tokens,
                    context_emb,
                    t_mod,
                    freqs,
                    context_mask=context_mask_attn,
                )

        return self.post_dit(x_tokens, pre_state)
