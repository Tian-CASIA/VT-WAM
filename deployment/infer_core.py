"""VT-WAM robot inference: load checkpoint, run visual-cache or joint inference."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / "src"):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from deployment.observation import (
    build_tactile_deform_volume,
    denormalize_action_tensor,
    load_cached_text_context,
    normalize_proprio_numpy,
    wrist_numpy_to_input_image,
)
from vtwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from vtwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

logger = logging.getLogger(__name__)

InferenceMode = Literal["visual_cache", "joint"]


def project_root() -> Path:
    return _ROOT


def _mixed_precision_to_dtype(mixed_precision: str) -> torch.dtype:
    key = str(mixed_precision).strip().lower()
    if key == "fp16":
        return torch.float16
    if key == "bf16":
        return torch.bfloat16
    return torch.float32


def _resolve_dataset_stats_path(cfg: DictConfig) -> Path:
    explicit = cfg.EVALUATION.get("dataset_stats_path")
    candidates: list[Path] = []
    if explicit is not None and str(explicit).strip() not in {"", "null", "None"}:
        candidates.append(Path(os.path.expanduser(os.path.expandvars(str(explicit)))))
    ckpt = Path(os.path.expanduser(os.path.expandvars(str(cfg.ckpt))))
    for parent in list(ckpt.parents)[:4]:
        candidates.append(parent / "dataset_stats.json")
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(
        "Could not find dataset_stats.json. Pass EVALUATION.dataset_stats_path=... "
        "or place dataset_stats.json next to the checkpoint."
    )


def compose_infer_cfg(*, overrides: list[str] | None = None) -> DictConfig:
    cdir = _ROOT / "configs"
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(cdir)):
        return compose(config_name="robot_infer", overrides=list(overrides or []))


class VTWAMRobotInference:
    """Load a trained VT-WAM checkpoint and run robot inference."""

    def __init__(self, cfg: DictConfig):
        if cfg.ckpt is None or str(cfg.ckpt).strip() in {"", "null", "None"}:
            raise ValueError("Set ckpt=/path/to/step_XXXXXX.pt")

        self.cfg = cfg
        device = cfg.EVALUATION.get("device")
        self.device = torch.device(str(device) if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        model_dtype = _mixed_precision_to_dtype(str(cfg.get("mixed_precision", "bf16")))

        model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
        self.model = instantiate(model_cfg, model_dtype=model_dtype, device=str(self.device))
        self.model.load_checkpoint(str(cfg.ckpt))
        self.model = self.model.to(self.device).eval()

        stats_path = _resolve_dataset_stats_path(cfg)
        dataset_stats = load_dataset_stats_from_json(str(stats_path))
        self.processor = instantiate(cfg.data.train.processor).eval()
        self.processor.set_normalizer_from_stats(dataset_stats)
        logger.info("Loaded dataset stats: %s", stats_path)

        ah = cfg.EVALUATION.get("action_horizon")
        self.action_horizon = int(cfg.data.train.num_frames) - 1 if ah is None else int(ah)
        self.num_inference_steps = int(
            cfg.EVALUATION.get("num_inference_steps", cfg.get("eval_num_inference_steps", 10))
        )
        self.num_frames = int(cfg.data.train.num_frames)
        freq = int(cfg.data.train.get("action_video_freq_ratio", 1))
        self.num_video_frames = (self.num_frames - 1) // freq + 1
        self.context_len = int(cfg.data.train.get("context_len", 128))
        self.video_size = tuple(int(x) for x in cfg.data.train.get("video_size", [128, 128]))
        self.has_tactile_expert = getattr(self.model, "tactile_expert", None) is not None
        cache_dir = os.environ.get(
            "VTWAM_TEXT_EMBED_CACHE",
            str(_ROOT / "data" / "text_embeds_cache"),
        )
        self.text_cache_dir = Path(cache_dir)

    def infer_numpy(
        self,
        wrist: np.ndarray,
        state: np.ndarray,
        instruction: str,
        *,
        tactile1_deform: np.ndarray | None = None,
        tactile2_deform: np.ndarray | None = None,
        inference_mode: InferenceMode = "visual_cache",
    ) -> dict[str, Any]:
        mode = str(inference_mode).strip()
        if mode not in {"visual_cache", "joint"}:
            raise ValueError(f"Unsupported inference_mode={inference_mode!r}; use visual_cache or joint.")
        if not self.has_tactile_expert:
            raise ValueError("VT-WAM robot inference requires a 3-expert checkpoint with tactile_expert.")
        if tactile1_deform is None or tactile2_deform is None:
            raise ValueError("tactile1_deform and tactile2_deform are required for VT-WAM deform inference.")

        input_image = wrist_numpy_to_input_image(
            wrist,
            video_size=self.video_size,
            device=self.device,
            dtype=self.model.torch_dtype,
        )
        proprio = normalize_proprio_numpy(np.asarray(state, dtype=np.float32), self.processor)
        proprio = proprio.to(device=self.device, dtype=self.model.torch_dtype)
        prompt = DEFAULT_PROMPT.format(task=str(instruction))
        context, context_mask = load_cached_text_context(
            prompt,
            self.text_cache_dir,
            self.context_len,
            device=self.device,
            dtype=self.model.torch_dtype,
        )
        deform_volume = build_tactile_deform_volume(
            tactile1_deform,
            tactile2_deform,
            num_video_frames=self.num_video_frames,
            device=self.device,
            dtype=self.model.torch_dtype,
        )

        infer_kwargs: dict[str, Any] = {
            "prompt": None,
            "context": context,
            "context_mask": context_mask,
            "input_image": input_image,
            "num_video_frames": self.num_video_frames,
            "action_horizon": self.action_horizon,
            "proprio": proprio,
            "negative_prompt": str(self.cfg.EVALUATION.get("negative_prompt", "")),
            "text_cfg_scale": float(self.cfg.EVALUATION.get("text_cfg_scale", 1.0)),
            "num_inference_steps": self.num_inference_steps,
            "sigma_shift": (
                None
                if self.cfg.EVALUATION.get("sigma_shift") is None
                else float(self.cfg.EVALUATION.get("sigma_shift"))
            ),
            "seed": None if self.cfg.get("seed") is None else int(self.cfg.seed),
            "rand_device": str(self.cfg.EVALUATION.get("rand_device", "cpu")),
            "tiled": bool(self.cfg.EVALUATION.get("tiled", False)),
            "input_tactile_deform_volume": deform_volume,
        }

        with torch.no_grad():
            if mode == "joint":
                pred = self.model.infer_joint(**infer_kwargs, test_action_with_infer_action=False)
            else:
                pred = self.model.infer_visual_cache(**infer_kwargs)

        action = denormalize_action_tensor(pred["action"], self.processor)
        return {
            "action": np.asarray(action, dtype=np.float32),
            "inference_mode": mode,
            "action_horizon": self.action_horizon,
        }
