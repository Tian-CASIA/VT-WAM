from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .wan_video_dit import flash_attention, modulate, rope_apply
from vtwam.utils.logging_config import get_logger

logger = get_logger(__name__)


def build_mot_attention_mask_three_experts_first_frame_anchor(
    video_self_mask: torch.Tensor,
    tactile_self_mask: torch.Tensor,
    *,
    video_seq_len: int,
    tactile_seq_len: int,
    action_seq_len: int,
    video_tokens_per_frame: int,
    tactile_tokens_per_frame: int,
    device: torch.device,
    action_tactile_full: bool = False,
    video_tactile_attn_mode: str = "off",
    video_tactile_window: int = 0,
    mot_attention_topology: str = "asymmetric",
) -> torch.Tensor:
    if video_tactile_attn_mode != "off":
        raise ValueError(
            "`video_tactile_attn_mode` must be 'off' for the paper VT-WAM asymmetric mask, "
            f"got {video_tactile_attn_mode!r}."
        )
    if str(mot_attention_topology or "asymmetric").strip().lower() != "asymmetric":
        raise ValueError(
            "`mot_attention_topology` must be 'asymmetric' for the paper VT-WAM mask, "
            f"got {mot_attention_topology!r}."
        )

    sv, st, sa = int(video_seq_len), int(tactile_seq_len), int(action_seq_len)
    if video_self_mask.shape != (sv, sv):
        raise ValueError(
            f"`video_self_mask` must be [{sv}, {sv}], got {tuple(video_self_mask.shape)}"
        )
    if tactile_self_mask.shape != (st, st):
        raise ValueError(
            f"`tactile_self_mask` must be [{st}, {st}], got {tuple(tactile_self_mask.shape)}"
        )
    pv = min(int(video_tokens_per_frame), sv)
    pt = min(int(tactile_tokens_per_frame), st)
    total = sv + st + sa
    mask = torch.zeros((total, total), dtype=torch.bool, device=device)

    mask[:sv, :sv] = video_self_mask.to(device=device)
    mask[sv : sv + st, sv : sv + st] = tactile_self_mask.to(device=device)

    mask[sv : sv + st, :pv] = True

    mask[sv + st :, :pv] = True
    if action_tactile_full:
        mask[sv + st :, sv : sv + st] = True
    else:
        mask[sv + st :, sv : sv + pt] = True

    mask[sv + st :, sv + st :] = True
    return mask


class MoT(nn.Module):
    def __init__(
        self,
        mixtures: Dict[str, nn.Module],
        mot_checkpoint_mixed_attn: bool = True,
    ):
        super().__init__()
        if not mixtures:
            raise ValueError("`mixtures` cannot be empty.")
        if "video" not in mixtures or "action" not in mixtures:
            raise ValueError("`mixtures` must include both 'video' and 'action' experts.")
        keys = set(mixtures.keys())
        if keys not in ({"video", "action"}, {"video", "tactile", "action"}):
            raise ValueError(
                "`mixtures` keys must be {'video','action'} or {'video','tactile','action'}, "
                f"got {keys}"
            )

        self.mixtures = nn.ModuleDict(mixtures)
        self.expert_order = (
            ["video", "tactile", "action"] if "tactile" in keys else ["video", "action"]
        )
        self.mot_checkpoint_mixed_attn = mot_checkpoint_mixed_attn
        if mot_checkpoint_mixed_attn:
            logger.info("Using gradient checkpointing for mixture attention. This will save memory but use more computation.")

        first_expert = self.mixtures[self.expert_order[0]]
        self.num_layers = len(first_expert.blocks)
        self.num_heads = first_expert.num_heads
        self.attn_head_dim = first_expert.attn_head_dim

        for name in self.expert_order[1:]:
            expert = self.mixtures[name]
            if len(expert.blocks) != self.num_layers:
                raise ValueError(
                    f"All experts must have same number of layers; got {self.num_layers} and {len(expert.blocks)}"
                )
            if expert.num_heads != self.num_heads:
                raise ValueError(
                    f"All experts must have same num_heads; got {self.num_heads} and {expert.num_heads}"
                )
            if expert.attn_head_dim != self.attn_head_dim:
                raise ValueError(
                    "All experts must have same attn_head_dim; "
                    f"got {self.attn_head_dim} and {expert.attn_head_dim}"
                )

        logger.info(f"Initialized MoT with experts: {self.expert_order}, num_layers={self.num_layers}")
        for name in self.expert_order:
            expert = self.mixtures[name]
            logger.info(f"  Expert '{name}': num_params={sum(p.numel() for p in expert.parameters()) / 1e9:.2f} B")

    @staticmethod
    def _split_modulation(block, t_mod: torch.Tensor):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1

        base_mod = block.modulation.to(dtype=t_mod.dtype, device=t_mod.device)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (base_mod + t_mod).chunk(6, dim=chunk_dim)
        if has_seq:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2),
                scale_msa.squeeze(2),
                gate_msa.squeeze(2),
                shift_mlp.squeeze(2),
                scale_mlp.squeeze(2),
                gate_mlp.squeeze(2),
            )
        return shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp

    def _mixed_attention(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        attn_mask = attention_mask.to(device=q_cat.device)

        def _forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return flash_attention(q=q, k=k, v=v, num_heads=self.num_heads, ctx_mask=attn_mask)

        if self.mot_checkpoint_mixed_attn and self.training:
            return torch.utils.checkpoint.checkpoint(
                _forward,
                q_cat,
                k_cat,
                v_cat,
                use_reentrant=False,
            )
        return _forward(q_cat, k_cat, v_cat)

    @staticmethod
    def _apply_action_layer_film(
        x: torch.Tensor,
        *,
        layer_idx: int,
        action_layer_film: Optional[torch.Tensor],
        action_film_layers: Optional[tuple[int, ...]],
    ) -> torch.Tensor:
        if action_layer_film is None:
            return x
        if action_film_layers is not None and int(layer_idx) not in action_film_layers:
            return x
        if action_layer_film.ndim != 4 or action_layer_film.shape[2] != 2:
            raise ValueError(
                "`action_layer_film` must be [B,num_layers,2,D], "
                f"got {tuple(action_layer_film.shape)}."
            )
        if int(layer_idx) >= int(action_layer_film.shape[1]):
            raise ValueError(
                f"`action_layer_film` has only {action_layer_film.shape[1]} layers, "
                f"cannot index layer {layer_idx}."
            )
        gamma, beta = action_layer_film[:, int(layer_idx)].to(device=x.device, dtype=x.dtype).unbind(dim=1)
        if gamma.shape[-1] != x.shape[-1] or beta.shape[-1] != x.shape[-1]:
            raise ValueError(
                "`action_layer_film` hidden dim must match action token dim: "
                f"film={gamma.shape[-1]} tokens={x.shape[-1]}."
            )
        return x * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)

    @staticmethod
    def _apply_expert_post_block(
        block,
        residual_x: torch.Tensor,
        mixed_attn_out: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        x = block.gate(residual_x, gate_msa, block.self_attn.o(mixed_attn_out))

        if context_payload is not None:
            context = context_payload.get("context")
            if context is not None:
                context_mask = context_payload.get("mask")
                if context_mask is not None and context_mask.dim() == 3:
                    context_mask = context_mask.unsqueeze(1)
                x = x + block.cross_attn(block.norm3(x), context, ctx_mask=context_mask)

        mlp_input = modulate(block.norm2(x), shift_mlp, scale_mlp)
        x = block.gate(x, gate_mlp, block.ffn(mlp_input))
        return x

    def _build_expert_attention_io(
        self,
        expert,
        block,
        x: torch.Tensor,
        freqs: torch.Tensor,
        t_mod: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        bool,
    ]:
        """Build per-expert attention tensors and post-block states.

        Args:
            expert: Expert module that owns this `block`; only used to read
                `use_gradient_checkpointing`.
            block: Transformer block for current layer (`expert.blocks[layer_idx]`).
            x: Current expert tokens, shape [B, S, D].
            freqs: RoPE frequencies aligned with token sequence, shape [S, 1, rope_dim].
            t_mod: Time modulation tensor for this expert/layer.

        Returns:
            q: Query after q-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            k: Key after k-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            v: Value after v-proj, shape [B, S, H*Dh].
            residual_x: Original input `x` for residual path in post block.
            gate_msa: Gating tensor for self-attention residual branch.
            shift_mlp: Shift tensor for MLP modulation.
            scale_mlp: Scale tensor for MLP modulation.
            gate_mlp: Gating tensor for MLP residual branch.
            use_gradient_checkpointing: Whether this expert enables checkpointing.
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self._split_modulation(block, t_mod)
        attn_input = modulate(block.norm1(x), shift_msa, scale_msa)

        q = block.self_attn.norm_q(block.self_attn.q(attn_input))
        k = block.self_attn.norm_k(block.self_attn.k(attn_input))
        v = block.self_attn.v(attn_input)

        q = rope_apply(q, freqs, block.num_heads)
        k = rope_apply(k, freqs, block.num_heads)

        use_gradient_checkpointing = bool(getattr(expert, "use_gradient_checkpointing", False))
        return (
            q,
            k,
            v,
            x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            use_gradient_checkpointing,
        )

    def _apply_post_with_optional_checkpoint(
        self,
        block,
        residual_x: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        use_gradient_checkpointing: bool,
        mixed_slice: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        """Apply post-attention computations, with optional checkpointing.

        Args:
            block: Transformer block for current layer.
            residual_x: Residual input tokens before attention update, shape [B, S, D].
            gate_msa: Gating tensor used after mixed self-attention.
            shift_mlp: Shift tensor for MLP input modulation.
            scale_mlp: Scale tensor for MLP input modulation.
            gate_mlp: Gating tensor used after MLP.
            use_gradient_checkpointing: If True and training, checkpoint this post block.
            mixed_slice: Mixed-attention output for this expert, shape [B, S, H*Dh].
            context_payload: Optional dict for cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, S, L] or [B, 1, S, L]

        Returns:
            Updated expert tokens after self-attn residual, optional cross-attn, and MLP.
        """
        def _post_fn(
            _mixed_slice: torch.Tensor,
            _x: torch.Tensor,
            _gate_msa: torch.Tensor,
            _shift_mlp: torch.Tensor,
            _scale_mlp: torch.Tensor,
            _gate_mlp: torch.Tensor,
            _block=block,
            _context_payload=context_payload,
        ) -> torch.Tensor:
            return self._apply_expert_post_block(
                block=_block,
                residual_x=_x,
                mixed_attn_out=_mixed_slice,
                gate_msa=_gate_msa,
                shift_mlp=_shift_mlp,
                scale_mlp=_scale_mlp,
                gate_mlp=_gate_mlp,
                context_payload=_context_payload,
            )

        if use_gradient_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(
                _post_fn,
                mixed_slice,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_reentrant=False,
            )
        return _post_fn(
            mixed_slice,
            residual_x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        )

    def prefill_video_cache(
        self,
        video_tokens: torch.Tensor,
        video_freqs: torch.Tensor,
        video_t_mod: torch.Tensor,
        video_context_payload: Optional[dict],
        video_attention_mask: torch.Tensor,
    ) -> list[dict[str, torch.Tensor]]:
        """Prefill video branch once and cache per-layer K/V for action denoising.

        Args:
            video_tokens: Video tokens before layer 0, shape [B, Sv, D].
            video_freqs: Video RoPE frequencies, shape [Sv, 1, rope_dim].
            video_t_mod: Video time modulation tensor.
            video_context_payload: Optional dict for video cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, Sv, L] or [B, 1, Sv, L]
            video_attention_mask: Video self-attention mask, shape [Sv, Sv].

        Returns:
            Layer-wise cache list with length `num_layers`.
            Each entry contains:
                - `k`: video key tensor [B, Sv, H*Dh]
                - `v`: video value tensor [B, Sv, H*Dh]
        """
        if "video" not in self.mixtures:
            raise ValueError("MoT requires `video` expert for `prefill_video_cache`.")
        if video_attention_mask.ndim != 2:
            raise ValueError(
                f"`video_attention_mask` must be 2D [S,S], got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_attention_mask.shape[1]:
            raise ValueError(
                f"`video_attention_mask` must be square, got shape {tuple(video_attention_mask.shape)}"
            )
        if video_attention_mask.shape[0] != video_tokens.shape[1]:
            raise ValueError(
                "`video_attention_mask` seq length mismatch: "
                f"mask={video_attention_mask.shape[0]} vs tokens={video_tokens.shape[1]}"
            )

        expert = self.mixtures["video"]
        x = video_tokens
        kv_cache: list[dict[str, torch.Tensor]] = []
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            (
                q,
                k,
                v,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=video_freqs,
                t_mod=video_t_mod,
            )
            mixed = self._mixed_attention(
                q_cat=q,
                k_cat=k,
                v_cat=v,
                attention_mask=video_attention_mask,
            )
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=video_context_payload,
            )
            kv_cache.append({"k": k, "v": v})
        return kv_cache

    def prefill_tactile_cache_with_video_kv(
        self,
        tactile_tokens: torch.Tensor,
        tactile_freqs: torch.Tensor,
        tactile_t_mod: torch.Tensor,
        tactile_context_payload: Optional[dict],
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
        tactile_seq_len: int,
    ) -> list[dict[str, torch.Tensor]]:
        """Propagate tactile tokens layer-wise using cached video K/V (tactile Q × [video|tactile] keys).

        Used for 3-expert ``infer_action``: video branch is prefilled in isolation; tactile branch
        then runs with the same per-layer video K/V as in full MoT (tactile rows of the joint mask).
        """
        if "tactile" not in self.mixtures:
            raise ValueError("`prefill_tactile_cache_with_video_kv` requires a `tactile` expert.")
        if len(video_kv_cache) != self.num_layers:
            raise ValueError(
                f"`video_kv_cache` must contain {self.num_layers} layers, got {len(video_kv_cache)}."
            )
        sv = int(video_seq_len)
        st = int(tactile_seq_len)
        if attention_mask.shape[0] < sv + st or attention_mask.shape[1] < sv + st:
            raise ValueError(
                f"`attention_mask` too small for video+tactile: need at least [{sv + st}, {sv + st}], "
                f"got {tuple(attention_mask.shape)}"
            )
        tactile_attention_mask = attention_mask[sv : sv + st, : sv + st]

        expert = self.mixtures["tactile"]
        x = tactile_tokens
        tactile_kv_cache: list[dict[str, torch.Tensor]] = []
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            (
                q_tac,
                k_tac,
                v_tac,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=tactile_freqs,
                t_mod=tactile_t_mod,
            )
            layer_video = video_kv_cache[layer_idx]
            k_video = layer_video["k"]
            v_video = layer_video["v"]
            if k_video.shape[1] != sv or v_video.shape[1] != sv:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` seq len mismatch, expected sv={sv}."
                )
            k_cat = torch.cat([k_video, k_tac], dim=1)
            v_cat = torch.cat([v_video, v_tac], dim=1)
            mixed = self._mixed_attention(
                q_cat=q_tac,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=tactile_attention_mask,
            )
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=tactile_context_payload,
            )
            tactile_kv_cache.append({"k": k_tac, "v": v_tac})
        return tactile_kv_cache

    def forward_action_with_video_cache(
        self,
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context_payload: Optional[dict],
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
        action_layer_film: Optional[torch.Tensor] = None,
        action_film_layers: Optional[tuple[int, ...]] = None,
    ) -> torch.Tensor:
        """Run action branch with cached video K/V instead of recomputing video tokens.

        Args:
            action_tokens: Action tokens before layer 0, shape [B, Sa, D].
            action_freqs: Action RoPE frequencies, shape [Sa, 1, rope_dim].
            action_t_mod: Action time modulation tensor.
            action_context_payload: Optional dict for action cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, Sa, L] or [B, 1, Sa, L]
            video_kv_cache: Layer-wise cached video K/V from `prefill_video_cache`.
            attention_mask: Joint [video+action] mask, shape [Sv+Sa, Sv+Sa].
            video_seq_len: Video token count `Sv` in the joint sequence prefix.

        Returns:
            Updated action tokens after all layers, shape [B, Sa, D].
        """
        if "action" not in self.mixtures:
            raise ValueError("MoT requires `action` expert for `forward_action_with_video_cache`.")
        if len(video_kv_cache) != self.num_layers:
            raise ValueError(
                f"`video_kv_cache` must contain {self.num_layers} layers, got {len(video_kv_cache)}."
            )
        if attention_mask.ndim != 2:
            raise ValueError(f"`attention_mask` must be 2D [S,S], got shape {tuple(attention_mask.shape)}")
        if attention_mask.shape[0] != attention_mask.shape[1]:
            raise ValueError(f"`attention_mask` must be square, got shape {tuple(attention_mask.shape)}")

        action_seq_len = int(action_tokens.shape[1])
        total_seq_len = int(video_seq_len) + action_seq_len
        if attention_mask.shape[0] != total_seq_len:
            raise ValueError(
                "`attention_mask` seq length mismatch: "
                f"mask={attention_mask.shape[0]} vs expected_total={total_seq_len}"
            )
        action_attention_mask = attention_mask[video_seq_len:total_seq_len, :total_seq_len]

        expert = self.mixtures["action"]
        x = action_tokens
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            x = self._apply_action_layer_film(
                x,
                layer_idx=layer_idx,
                action_layer_film=action_layer_film,
                action_film_layers=action_film_layers,
            )
            (
                q_action,
                k_action,
                v_action,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=action_freqs,
                t_mod=action_t_mod,
            )
            layer_cache = video_kv_cache[layer_idx]
            if "k" not in layer_cache or "v" not in layer_cache:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` must contain `k` and `v`."
                )

            k_video = layer_cache["k"]
            v_video = layer_cache["v"]
            if k_video.shape[1] != video_seq_len or v_video.shape[1] != video_seq_len:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` seq len mismatch, expected {video_seq_len}."
                )

            k_cat = torch.cat([k_video, k_action], dim=1)
            v_cat = torch.cat([v_video, v_action], dim=1)
            mixed = self._mixed_attention(
                q_cat=q_action,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=action_attention_mask,
            )
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=action_context_payload,
            )
        return x

    def forward_action_with_video_tactile_cache(
        self,
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context_payload: Optional[dict],
        video_kv_cache: list[dict[str, torch.Tensor]],
        tactile_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
        tactile_seq_len: int,
        action_layer_film: Optional[torch.Tensor] = None,
        action_film_layers: Optional[tuple[int, ...]] = None,
    ) -> torch.Tensor:
        """Run action branch with cached video + tactile K/V (3-expert MoT, ``infer_action``)."""
        if "action" not in self.mixtures or "tactile" not in self.mixtures:
            raise ValueError("`forward_action_with_video_tactile_cache` requires `video`, `tactile`, and `action`.")
        if len(video_kv_cache) != self.num_layers or len(tactile_kv_cache) != self.num_layers:
            raise ValueError(
                f"Caches must have {self.num_layers} layers, got video={len(video_kv_cache)} tactile={len(tactile_kv_cache)}."
            )
        sv = int(video_seq_len)
        st = int(tactile_seq_len)
        action_seq_len = int(action_tokens.shape[1])
        total_seq_len = sv + st + action_seq_len
        if attention_mask.shape[0] < total_seq_len or attention_mask.shape[1] < total_seq_len:
            raise ValueError(
                f"`attention_mask` too small for 3-expert action: need [{total_seq_len}, {total_seq_len}], "
                f"got {tuple(attention_mask.shape)}"
            )
        action_attention_mask = attention_mask[sv + st : total_seq_len, :total_seq_len]

        expert = self.mixtures["action"]
        x = action_tokens
        for layer_idx in range(self.num_layers):
            block = expert.blocks[layer_idx]
            x = self._apply_action_layer_film(
                x,
                layer_idx=layer_idx,
                action_layer_film=action_layer_film,
                action_film_layers=action_film_layers,
            )
            (
                q_action,
                k_action,
                v_action,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_gradient_checkpointing,
            ) = self._build_expert_attention_io(
                expert=expert,
                block=block,
                x=x,
                freqs=action_freqs,
                t_mod=action_t_mod,
            )
            layer_v = video_kv_cache[layer_idx]
            layer_t = tactile_kv_cache[layer_idx]
            k_video = layer_v["k"]
            v_video = layer_v["v"]
            k_tac = layer_t["k"]
            v_tac = layer_t["v"]
            if k_video.shape[1] != sv or k_tac.shape[1] != st:
                raise ValueError(
                    f"Cache seq len mismatch at layer {layer_idx}: expected video={sv}, tactile={st}."
            )
            k_cat = torch.cat([k_video, k_tac, k_action], dim=1)
            v_cat = torch.cat([v_video, v_tac, v_action], dim=1)
            mixed = self._mixed_attention(
                q_cat=q_action,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=action_attention_mask,
            )
            x = self._apply_post_with_optional_checkpoint(
                block=block,
                residual_x=residual_x,
                gate_msa=gate_msa,
                shift_mlp=shift_mlp,
                scale_mlp=scale_mlp,
                gate_mlp=gate_mlp,
                use_gradient_checkpointing=use_gradient_checkpointing,
                mixed_slice=mixed,
                context_payload=action_context_payload,
            )
        return x

    def forward_tactile_action_with_video_cache(
        self,
        tactile_tokens: torch.Tensor,
        tactile_freqs: torch.Tensor,
        tactile_t_mod: torch.Tensor,
        tactile_context_payload: Optional[dict],
        action_tokens: torch.Tensor,
        action_freqs: torch.Tensor,
        action_t_mod: torch.Tensor,
        action_context_payload: Optional[dict],
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
        tactile_seq_len: int,
        action_layer_film: Optional[torch.Tensor] = None,
        action_film_layers: Optional[tuple[int, ...]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run **tactile + action** branches jointly with a frozen video K/V cache.

        Used for ``infer_visual_cache`` inference path:
        the video branch is prefilled once from the first-frame image (same as
        ``infer_action``); tactile and action are both denoised step by step, jointly
        attending to the cached video K/V while also attending to each other.

        Layer-wise behavior (matches full 3E MoT mask rows for T and A):

            q_cat = [q_tactile; q_action]
            k_cat = [k_video_cache; k_tactile; k_action]
            v_cat = [v_video_cache; v_tactile; v_action]
            attn_mask slice = attention_mask[Sv : Sv+St+Sa, : Sv+St+Sa]

        After the mixed attention, the tactile / action chunks are routed back to
        each expert's own post-attention block (AdaLN gate, cross-attn to text,
        FFN). This is semantically equivalent to running the full MoT where the
        video tokens have been frozen to their first-frame-conditioned values.

        Shapes:
            - ``tactile_tokens``: [B, St, D]; ``action_tokens``: [B, Sa, D]
            - ``video_kv_cache[l]['k' / 'v']``: [B, Sv, H*Dh]
            - ``attention_mask``: [>= Sv+St+Sa, >= Sv+St+Sa] (built by
              ``_build_mot_attention_mask`` for the full 3E sequence).

        Returns:
            A tuple ``(tactile_out, action_out)`` with the same shapes as the
            inputs, updated after all ``num_layers`` blocks.
        """
        if "tactile" not in self.mixtures or "action" not in self.mixtures:
            raise ValueError(
                "`forward_tactile_action_with_video_cache` requires `video`, `tactile`, and `action`."
            )
        if len(video_kv_cache) != self.num_layers:
            raise ValueError(
                f"`video_kv_cache` must contain {self.num_layers} layers, got {len(video_kv_cache)}."
            )
        if attention_mask.ndim != 2:
            raise ValueError(
                f"`attention_mask` must be 2D [S,S], got shape {tuple(attention_mask.shape)}"
            )
        if attention_mask.shape[0] != attention_mask.shape[1]:
            raise ValueError(
                f"`attention_mask` must be square, got shape {tuple(attention_mask.shape)}"
            )

        sv = int(video_seq_len)
        st = int(tactile_seq_len)
        sa = int(action_tokens.shape[1])
        total_seq_len = sv + st + sa
        if attention_mask.shape[0] < total_seq_len:
            raise ValueError(
                f"`attention_mask` too small for tactile+action: need [{total_seq_len}, {total_seq_len}], "
                f"got {tuple(attention_mask.shape)}"
            )
        if int(tactile_tokens.shape[1]) != st:
            raise ValueError(
                f"`tactile_tokens` seq len mismatch: got {tactile_tokens.shape[1]}, expected tactile_seq_len={st}."
            )

        ta_attention_mask = attention_mask[sv : total_seq_len, :total_seq_len]

        tactile_expert = self.mixtures["tactile"]
        action_expert = self.mixtures["action"]
        x_tac = tactile_tokens
        x_act = action_tokens
        for layer_idx in range(self.num_layers):
            block_tac = tactile_expert.blocks[layer_idx]
            block_act = action_expert.blocks[layer_idx]
            x_act = self._apply_action_layer_film(
                x_act,
                layer_idx=layer_idx,
                action_layer_film=action_layer_film,
                action_film_layers=action_film_layers,
            )

            (
                q_tac,
                k_tac,
                v_tac,
                residual_tac,
                gate_msa_tac,
                shift_mlp_tac,
                scale_mlp_tac,
                gate_mlp_tac,
                use_gc_tac,
            ) = self._build_expert_attention_io(
                expert=tactile_expert,
                block=block_tac,
                x=x_tac,
                freqs=tactile_freqs,
                t_mod=tactile_t_mod,
            )
            (
                q_act,
                k_act,
                v_act,
                residual_act,
                gate_msa_act,
                shift_mlp_act,
                scale_mlp_act,
                gate_mlp_act,
                use_gc_act,
            ) = self._build_expert_attention_io(
                expert=action_expert,
                block=block_act,
                x=x_act,
                freqs=action_freqs,
                t_mod=action_t_mod,
            )

            layer_video = video_kv_cache[layer_idx]
            k_video = layer_video["k"]
            v_video = layer_video["v"]
            if k_video.shape[1] != sv or v_video.shape[1] != sv:
                raise ValueError(
                    f"`video_kv_cache[{layer_idx}]` seq len mismatch, expected Sv={sv}."
                )

            q_cat = torch.cat([q_tac, q_act], dim=1)
            k_cat = torch.cat([k_video, k_tac, k_act], dim=1)
            v_cat = torch.cat([v_video, v_tac, v_act], dim=1)
            mixed = self._mixed_attention(
                q_cat=q_cat,
                k_cat=k_cat,
                v_cat=v_cat,
                attention_mask=ta_attention_mask,
            )
            mixed_tac = mixed[:, :st, :]
            mixed_act = mixed[:, st : st + sa, :]

            x_tac = self._apply_post_with_optional_checkpoint(
                block=block_tac,
                residual_x=residual_tac,
                gate_msa=gate_msa_tac,
                shift_mlp=shift_mlp_tac,
                scale_mlp=scale_mlp_tac,
                gate_mlp=gate_mlp_tac,
                use_gradient_checkpointing=use_gc_tac,
                mixed_slice=mixed_tac,
                context_payload=tactile_context_payload,
            )
            x_act = self._apply_post_with_optional_checkpoint(
                block=block_act,
                residual_x=residual_act,
                gate_msa=gate_msa_act,
                shift_mlp=shift_mlp_act,
                scale_mlp=scale_mlp_act,
                gate_mlp=gate_mlp_act,
                use_gradient_checkpointing=use_gc_act,
                mixed_slice=mixed_act,
                context_payload=action_context_payload,
            )

        return x_tac, x_act

    def forward(
        self,
        embeds_all: Dict[str, torch.Tensor],
        attention_mask: torch.Tensor,
        freqs_all: Dict[str, torch.Tensor],
        context_all: Dict[str, Optional[dict]],
        t_mod_all: Dict[str, torch.Tensor],
        action_layer_film: Optional[torch.Tensor] = None,
        action_film_layers: Optional[tuple[int, ...]] = None,
        avtag_layers: Optional[set[int]] = None,
        avtag_stop_env_key_grad: bool = False,
    ):
        missing = [k for k in self.expert_order if k not in embeds_all]
        if missing:
            raise ValueError(f"Missing expert tokens for {missing}")
        missing = [k for k in self.expert_order if k not in freqs_all]
        if missing:
            raise ValueError(f"Missing expert freqs for {missing}")
        missing = [k for k in self.expert_order if k not in t_mod_all]
        if missing:
            raise ValueError(f"Missing expert t_mod for {missing}")

        if attention_mask.ndim != 2:
            raise ValueError(f"`attention_mask` must be 2D [S, S], got shape {tuple(attention_mask.shape)}")
        if attention_mask.shape[0] != attention_mask.shape[1]:
            raise ValueError(f"`attention_mask` must be square, got shape {tuple(attention_mask.shape)}")

        tokens_all = {k: v for k, v in embeds_all.items()}
        capture_avtag = (
            avtag_layers is not None and len(avtag_layers) > 0
        )
        if capture_avtag:
            self._avtag_cache = {}
        else:
            self._avtag_cache = {}

        for layer_idx in range(self.num_layers):
            q_chunks = []
            k_chunks = []
            v_chunks = []
            cached = {}
            seq_lens = []

            for name in self.expert_order:
                expert = self.mixtures[name]
                block = expert.blocks[layer_idx]
                x = tokens_all[name]
                if name == "action":
                    x = self._apply_action_layer_film(
                        x,
                        layer_idx=layer_idx,
                        action_layer_film=action_layer_film,
                        action_film_layers=action_film_layers,
                    )
                freqs = freqs_all[name]
                t_mod = t_mod_all[name]

                (
                    q,
                    k,
                    v,
                    residual_x,
                    gate_msa,
                    shift_mlp,
                    scale_mlp,
                    gate_mlp,
                    use_gradient_checkpointing,
                ) = self._build_expert_attention_io(
                    expert=expert,
                    block=block,
                    x=x,
                    freqs=freqs,
                    t_mod=t_mod,
                )

                q_chunks.append(q)
                k_chunks.append(k)
                v_chunks.append(v)
                seq_lens.append(x.shape[1])
                cached[name] = {
                    "block": block,
                    "residual_x": residual_x,
                    "gate_msa": gate_msa,
                    "shift_mlp": shift_mlp,
                    "scale_mlp": scale_mlp,
                    "gate_mlp": gate_mlp,
                    "use_gradient_checkpointing": use_gradient_checkpointing,
                }

            q_cat = torch.cat(q_chunks, dim=1)
            k_cat = torch.cat(k_chunks, dim=1)
            v_cat = torch.cat(v_chunks, dim=1)

            total_seq = q_cat.shape[1]
            if attention_mask.shape[0] != total_seq:
                raise ValueError(
                    "Attention mask seq length mismatch: "
                    f"mask={attention_mask.shape[0]} vs tokens={total_seq}"
                )

            if capture_avtag and int(layer_idx) in avtag_layers:
                from .avtag_loss import compute_action_vt_probs

                sv = int(seq_lens[0])
                st = int(seq_lens[1]) if len(self.expert_order) >= 3 and "tactile" in self.expert_order else 0
                sa = int(seq_lens[-1])
                self._avtag_cache[int(layer_idx)] = compute_action_vt_probs(
                    q_cat,
                    k_cat,
                    attention_mask,
                    video_seq_len=sv,
                    tactile_seq_len=st,
                    action_seq_len=sa,
                    num_heads=int(self.num_heads),
                    epsilon=float(getattr(self, "_avtag_epsilon", 1e-6)),
                    stop_env_key_grad=bool(avtag_stop_env_key_grad),
                )

            mixed = self._mixed_attention(q_cat=q_cat, k_cat=k_cat, v_cat=v_cat, attention_mask=attention_mask)

            start = 0
            for name, seq_len in zip(self.expert_order, seq_lens):
                end = start + seq_len
                mixed_slice = mixed[:, start:end, :]
                cached_expert = cached[name]
                block = cached_expert["block"]
                context_payload = context_all.get(name)

                updated_tokens = self._apply_post_with_optional_checkpoint(
                    block=block,
                    residual_x=cached_expert["residual_x"],
                    gate_msa=cached_expert["gate_msa"],
                    shift_mlp=cached_expert["shift_mlp"],
                    scale_mlp=cached_expert["scale_mlp"],
                    gate_mlp=cached_expert["gate_mlp"],
                    use_gradient_checkpointing=cached_expert["use_gradient_checkpointing"],
                    mixed_slice=mixed_slice,
                    context_payload=context_payload,
                )

                tokens_all[name] = updated_tokens
                start = end

        return tokens_all
