#!/usr/bin/env python3
"""Validate a VT-WAM training setup without constructing the full model."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from hydra import compose, initialize
from hydra.utils import instantiate
from omegaconf import OmegaConf

from vtwam.utils.config_resolvers import register_default_resolvers


ROOT = Path(__file__).resolve().parents[1]


def _set_local_cache_defaults() -> None:
    cache_home = os.environ.get("XDG_CACHE_HOME")
    hf_home = (
        Path(cache_home).expanduser() / "vtwam" / "huggingface"
        if cache_home
        else ROOT.parent / ".cache" / "huggingface"
    )
    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ.setdefault("HF_DATASETS_CACHE", str(hf_home / "datasets"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(hf_home / "transformers"))
    os.environ.setdefault("DIFFSYNTH_MODEL_BASE_PATH", str(ROOT / "checkpoints"))


def _repo_path(path: str | os.PathLike[str]) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def _exists(path: str | os.PathLike[str], *, kind: str) -> bool:
    p = _repo_path(path)
    ok = p.is_dir() if kind == "dir" else p.is_file()
    status = "OK" if ok else "MISSING"
    print(f"[{status}] {kind}: {p}")
    return ok


def _exists_any(pattern: str | os.PathLike[str]) -> bool:
    pattern_path = _repo_path(pattern)
    matches = sorted(pattern_path.parent.glob(pattern_path.name))
    ok = any(p.is_file() for p in matches)
    status = "OK" if ok else "MISSING"
    print(f"[{status}] file pattern: {pattern_path}")
    if ok:
        for match in matches:
            if match.is_file():
                print(f"       match: {match}")
    return ok


def _check_dataset_metadata(dataset_dir: str | os.PathLike[str]) -> bool:
    root = _repo_path(dataset_dir)
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        print(f"[MISSING] file: {info_path}")
        return False
    try:
        info = json.loads(info_path.read_text())
    except json.JSONDecodeError as exc:
        print(f"[MISMATCH] invalid json: {info_path} ({exc})")
        return False
    ok = True
    total_episodes = info.get("total_episodes")
    if isinstance(total_episodes, int) and total_episodes > 0:
        print(f"[OK] episodes: {root.name}={total_episodes}")
    else:
        print(f"[MISMATCH] episodes: {root.name} expected > 0, got {total_episodes}")
        ok = False
    features = info.get("features", {})
    if "contact_label" in features:
        print(f"[OK] contact_label: {root.name}")
    else:
        print(f"[MISMATCH] contact_label missing in {info_path}")
        ok = False
    return ok


def _visual_asset_paths(cfg) -> dict[str, Path]:
    base = _repo_path(os.environ.get("DIFFSYNTH_MODEL_BASE_PATH", ROOT / "checkpoints"))
    model_id = str(cfg.model.model_id)
    tokenizer_model_id = str(cfg.model.tokenizer_model_id)
    redirect_common = bool(cfg.model.get("redirect_common_files", True))
    if redirect_common:
        common = base / "DiffSynth-Studio" / "Wan-Series-Converted-Safetensors"
        text_encoder = common / "models_t5_umt5-xxl-enc-bf16.safetensors"
        video_vae = common / "Wan2.2_VAE.safetensors"
    else:
        model_root = base / model_id
        text_encoder = model_root / "models_t5_umt5-xxl-enc-bf16.pth"
        video_vae = model_root / "Wan2.2_VAE.pth"
    return {
        "dit_glob": base / model_id / "diffusion_pytorch_model*.safetensors",
        "video_vae": video_vae,
        "text_encoder": text_encoder,
        "tokenizer": base / tokenizer_model_id / "google" / "umt5-xxl",
    }


def main() -> int:
    _set_local_cache_defaults()

    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="insert_plug")
    parser.add_argument(
        "--model",
        default=None,
        choices=["visual_wam", "vtwam_wo_avtag", "vtwam"],
        help="Hydra model variant (default: task config, usually vtwam).",
    )
    parser.add_argument("--sample", action="store_true", help="Instantiate dataset and read one sample.")
    args = parser.parse_args()

    register_default_resolvers()
    overrides = [f"task={args.task}"]
    if args.model:
        overrides.append(f"model={args.model}")
    with initialize(config_path="../configs", version_base="1.3"):
        cfg = compose(config_name="train", overrides=overrides)

    print(f"task: {args.task}")
    print(f"model: {args.model or 'task default'}")
    print("model target:", cfg.model._target_)
    print("data target:", cfg.data.train._target_)
    print("dataset dirs:")
    ok = True
    for dataset_dir in cfg.data.train.dataset_dirs:
        ok = _exists(dataset_dir, kind="dir") and ok
        if _repo_path(dataset_dir).is_dir():
            ok = _check_dataset_metadata(dataset_dir) and ok
    ok = _exists(cfg.data.train.text_embedding_cache_dir, kind="dir") and ok
    visual_paths = _visual_asset_paths(cfg)
    ok = _exists_any(visual_paths["dit_glob"]) and ok
    ok = _exists(visual_paths["video_vae"], kind="file") and ok
    ok = _exists(visual_paths["text_encoder"], kind="file") and ok
    ok = _exists(visual_paths["tokenizer"], kind="dir") and ok
    ok = _exists(cfg.model.action_dit_pretrained_path, kind="file") and ok
    has_tactile_expert = cfg.model.get("tactile_dit_config", None) is not None
    if has_tactile_expert:
        ok = _exists(cfg.model.tactile_vae_ckpt, kind="file") and ok
        ok = _exists(cfg.model.tactile_reference_normalizer_pth, kind="file") and ok
    if ok and has_tactile_expert:
        from vtwam.models.tactile_deform_latte_normalizer import load_tac_deform_latte_normalizer

        norm = load_tac_deform_latte_normalizer(cfg.model.tactile_reference_normalizer_pth, device="cpu")
        keys = sorted(getattr(norm, "params_dict", {}).keys())
        print("tactile normalizer keys:", keys)
        if keys != ["tactile"]:
            print("[MISMATCH] tactile normalizer should only contain ['tactile']")
            ok = False

    if args.sample:
        print("\ninstantiating dataset and reading sample[0]...")
        dataset = instantiate(cfg.data.train)
        sample = dataset[0]
        print("dataset_len:", len(dataset))
        for key in sorted(sample.keys()):
            value = sample[key]
            if hasattr(value, "shape"):
                print(f"{key}: shape={tuple(value.shape)} dtype={value.dtype}")
            else:
                print(f"{key}: {type(value).__name__}")

    if not ok:
        print()
        print("Missing or mismatched local assets under checkpoints/ or data/.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
