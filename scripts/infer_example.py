#!/usr/bin/env python3
"""Compare visual_cache vs joint inference on one local dataset frame (1 GPU)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", str(ROOT / "checkpoints"))
os.environ.setdefault("VTWAM_DATA_ROOT", str(ROOT / "data"))
os.environ.setdefault("VTWAM_TEXT_EMBED_CACHE", str(ROOT / "data" / "text_embeds_cache"))

from deployment.infer_core import VTWAMRobotInference, compose_infer_cfg


def _task_instruction(task: str) -> str:
    import json

    tasks_path = ROOT / "data" / task / "meta" / "tasks.jsonl"
    if tasks_path.is_file():
        with tasks_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                for key in ("task", "instruction", "language_instruction"):
                    if key in record and str(record[key]).strip():
                        return str(record[key]).strip()
                if len(record) == 1:
                    return str(next(iter(record.values()))).strip()
    return task.replace("_", " ")


def _task_from_overrides(overrides: list[str], default: str) -> str:
    task = default
    for item in overrides:
        if item.startswith("task="):
            task = item.split("=", 1)[1]
    return task.removesuffix(".yaml")


def _wrist_uint8_from_video_tensor(video: "torch.Tensor") -> np.ndarray:
    """``video`` is ``[C, T, H, W]`` in [-1, 1] (training dataset layout)."""
    frame = video[:, 0].permute(1, 2, 0).detach().cpu().numpy()
    return np.clip((frame + 1.0) * 0.5 * 255.0, 0, 255).astype(np.uint8)


def _obs_from_dataset(task: str, index: int = 0) -> tuple[dict[str, np.ndarray], str]:
    from hydra import compose, initialize
    from hydra.utils import instantiate
    from vtwam.utils.config_resolvers import register_default_resolvers

    register_default_resolvers()
    with initialize(config_path="../configs", version_base="1.3"):
        cfg = compose(config_name="train", overrides=[f"task={task}"])
    dataset = instantiate(cfg.data.train)
    sample = dataset[index]
    wrist = _wrist_uint8_from_video_tensor(sample["video"])
    state = sample["proprio"][0].numpy().astype(np.float32)
    td = sample["tactile_deform_volume"].numpy()
    t1 = td[0:3, 0, :35, :20].transpose(1, 2, 0).reshape(700, 3).astype(np.float32)
    t2 = td[3:6, 0, :35, :20].transpose(1, 2, 0).reshape(700, 3).astype(np.float32)
    return (
        {
            "wrist": wrist,
            "state": state,
            "tactile1_deform": t1,
            "tactile2_deform": t2,
        },
        _task_instruction(task),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="VT-WAM inference example (visual_cache vs joint)")
    parser.add_argument("--task", default="insert_plug")
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. ckpt=... EVALUATION.dataset_stats_path=...")
    args = parser.parse_args()

    overrides = list(args.overrides)
    if not any(o.startswith("task=") for o in overrides):
        overrides.append(f"task={args.task}")

    task = _task_from_overrides(overrides, args.task)
    cfg = compose_infer_cfg(overrides=overrides)
    engine = VTWAMRobotInference(cfg)
    obs, instruction = _obs_from_dataset(task, args.sample_index)

    print(f"task={task}  instruction={instruction!r}")
    for mode in ("visual_cache", "joint"):
        out = engine.infer_numpy(**obs, instruction=instruction, inference_mode=mode)
        action = out["action"]
        print(f"\n[{mode}] action shape={action.shape}")
        print(f"[{mode}] first step={action[0].tolist()}")


if __name__ == "__main__":
    main()
