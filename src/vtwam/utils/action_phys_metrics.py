"""Physical-space action errors for training logs (denorm path aligned with ``Wan22Trainer.evaluate``)."""

from __future__ import annotations

from typing import Optional

import torch


def flow_match_estimate_x0(
    noisy: torch.Tensor,
    velocity: torch.Tensor,
    timestep: torch.Tensor,
    num_train_timesteps: int,
) -> torch.Tensor:
    """Recover one estimate of clean *normalized* action: ``x0 = x_t - sigma * v`` with linear flow."""
    sigma = (timestep / float(num_train_timesteps)).to(dtype=noisy.dtype, device=noisy.device)
    while sigma.ndim < noisy.ndim:
        sigma = sigma.unsqueeze(-1)
    return noisy - sigma * velocity


def physical_action_l1_l2_denorm(
    processor,
    pred_norm_bt: torch.Tensor,
    gt_norm_bt: torch.Tensor,
    proprio_btd: torch.Tensor,
    action_is_pad: Optional[torch.Tensor],
) -> tuple[float, float]:
    """Mean L1 / mean L2 between denormalized pred and GT actions (batch mean of per-sample means).

    ``pred_norm_bt`` / ``gt_norm_bt``: ``[B, T, D]`` normalized trajectories.
    ``proprio_btd``: ``[B, T_state, D_state]`` as in training batches.
    """
    if pred_norm_bt.shape != gt_norm_bt.shape:
        raise ValueError(
            f"pred/gt shape mismatch: pred={tuple(pred_norm_bt.shape)} gt={tuple(gt_norm_bt.shape)}"
        )
    b, t, _d = pred_norm_bt.shape
    device_cpu = torch.device("cpu")
    pred_norm_bt = pred_norm_bt.detach().float().cpu()
    gt_norm_bt = gt_norm_bt.detach().float().cpu()
    proprio_btd = proprio_btd.detach().float().cpu()
    if action_is_pad is not None:
        action_is_pad = action_is_pad.detach().bool().cpu()
        if action_is_pad.shape != (b, t):
            raise ValueError(
                f"`action_is_pad` must be [B,T]={(b, t)}, got {tuple(action_is_pad.shape)}"
            )

    action_meta = processor.shape_meta["action"]
    state_meta = processor.shape_meta["state"]

    l1_acc = 0.0
    l2_acc = 0.0
    for bi in range(b):
        denorm: dict[str, torch.Tensor] = {}
        for name, raw in (("pred", pred_norm_bt[bi]), ("gt", gt_norm_bt[bi])):
            action_btd = raw.unsqueeze(0)
            batch = {
                "action": action_btd,
                "state": proprio_btd[bi : bi + 1],
            }
            batch = processor.action_state_merger.backward(batch)
            batch = processor.normalizer.backward(batch)
            merged_batch = {
                "action": {meta["key"]: batch["action"][meta["key"]].squeeze(0) for meta in action_meta},
                "state": {meta["key"]: batch["state"][meta["key"]].squeeze(0) for meta in state_meta},
            }
            merged_batch = processor.action_state_merger.forward(merged_batch)
            denorm_action = merged_batch["action"].unsqueeze(0)
            if denorm_action.ndim != 3 or denorm_action.shape[0] != 1:
                raise ValueError(
                    f"Denormalized {name} action must be [1,T,D], got {tuple(denorm_action.shape)}"
                )
            denorm[name] = denorm_action

        diff = denorm["pred"] - denorm["gt"]
        if action_is_pad is not None:
            m = ~action_is_pad[bi]
            if m.shape[0] != diff.shape[1]:
                raise ValueError("action_is_pad length mismatch vs action T")
            mask_3d = m.to(dtype=diff.dtype).view(1, t, 1)
            denom = float(m.sum().item()) * float(diff.shape[-1])
            denom = max(denom, 1.0)
            l1_acc += float((diff.abs() * mask_3d).sum().item() / denom)
            l2_acc += float(((diff * diff) * mask_3d).sum().item() / denom)
        else:
            l1_acc += float(diff.abs().mean().item())
            l2_acc += float((diff * diff).mean().item())

    n = float(b)
    return l1_acc / n, l2_acc / n
