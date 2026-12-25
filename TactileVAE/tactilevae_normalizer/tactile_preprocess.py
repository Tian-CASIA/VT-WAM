from __future__ import annotations

from typing import Any, Union

import torch
from einops import rearrange

from lattee.tactile_dataset.normalizer_util import LinearNormalizer


def load_linear_normalizer_from_checkpoint(
    path: str,
    map_location: Union[str, torch.device] = "cpu",
) -> LinearNormalizer:
    try:
        obj = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        obj = torch.load(path, map_location=map_location)
    if not isinstance(obj, LinearNormalizer):
        raise TypeError(
            f"Expected LinearNormalizer from {path}, got {type(obj)}. "
            "If this file was saved from another codebase, class paths may differ."
        )
    return obj


def get_tactile_field(normalizer: LinearNormalizer, key: str = "tactile"):
    return normalizer[key]


def preprocess_tactile_raw_to_tchw(
    tactile_raw: Union[torch.Tensor, Any],
    normalizer: LinearNormalizer,
    key: str = "tactile",
) -> torch.Tensor:
    tactile_data = torch.as_tensor(tactile_raw, dtype=torch.float32)
    tactile_data = tactile_data.reshape(-1, 35, 20, 6)
    tactile_data = normalizer[key](tactile_data)
    last_row = tactile_data[:, -1:, :, :]
    tactile_data = torch.cat([tactile_data, last_row], dim=1)
    tactile_data = rearrange(tactile_data, "t h w c -> t c h w")
    return tactile_data


def unnormalize_tactile_bcthw(
    x_bcthw: torch.Tensor,
    tactile_field,
) -> torch.Tensor:
    x = rearrange(x_bcthw, "b c t h w -> b t h w c")
    x = tactile_field.unnormalize(x)
    x = rearrange(x, "b t h w c -> b c t h w")
    return x


def attach_visual_action_placeholder(
    normalizer: LinearNormalizer,
    action_mode_key: str = "visual_action",
) -> None:
    """Attach the Latte visual-action placeholder when a downstream loader expects it."""
    from lattee.tactile_dataset.normalizer_util import preset_normalizer

    normalizer.params_dict[action_mode_key] = preset_normalizer(
        dim=2, input_min=-1, input_max=1
    )
