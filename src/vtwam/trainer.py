import logging
import json
import os
import re
from math import ceil
from pathlib import Path
from typing import Optional
import time

import numpy as np
import torch
from accelerate import Accelerator
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from .utils.action_phys_metrics import physical_action_l1_l2_denorm
from .utils.eval_viz import (
    compute_tac_deform_cos,
    compute_tac_deform_l2,
    eval_strip_cat_horizontal,
    pil_add_eval_header,
    save_tac_deform_quiver_eval_video,
    tactile_deform_volume_to_eval_np,
)
from .utils.fs import ensure_dir
from .utils.logging_config import get_logger, setup_logging
from .utils.pytorch_utils import set_global_seed
from .utils.samplers import ResumableEpochSampler
from .utils.video_io import save_mp4
from .utils.video_metrics import pil_frames_to_video_tensor, video_psnr

logger = get_logger(__name__)

class Wan22Trainer:
    @staticmethod
    def _contact_supervision_enabled(model: torch.nn.Module) -> bool:
        if getattr(model, "avtag_cfg", None) is not None:
            return True
        return False

    @staticmethod
    def _resolve_contact_label_key(model: torch.nn.Module) -> str:
        av = getattr(model, "avtag_cfg", None)
        if av is not None:
            return str(av.label_key)
        return "contact_label"

    @staticmethod
    def _assert_contact_label_data_if_needed(model: torch.nn.Module, train_dataset) -> None:
        """Fail fast when contact-dependent losses need labels but the data pipeline cannot provide them.

        Goal: avoid wasting compute on runs that cannot match the configured supervision (wrong or
        missing ``contact_label``, mixed LeRobot roots dropping the key, or anchor-only scalars
        instead of per-action-step targets).
        """
        if not Wan22Trainer._contact_supervision_enabled(model):
            return
        label_key = Wan22Trainer._resolve_contact_label_key(model)

        ld = getattr(train_dataset, "lerobot_dataset", None)
        dirs = getattr(ld, "dataset_dirs", None) if ld is not None else None
        if dirs:
            bad_meta: list[str] = []
            for dpath in dirs:
                info = Path(str(dpath)).expanduser().resolve() / "meta" / "info.json"
                if not info.is_file():
                    bad_meta.append(f"{dpath} (missing {info.name})")
                    continue
                try:
                    feats = json.loads(info.read_text(encoding="utf-8")).get("features", {})
                except Exception as e:
                    bad_meta.append(f"{dpath} (unreadable info.json: {e})")
                    continue
                if label_key not in feats:
                    bad_meta.append(f"{dpath} (meta/features has no {label_key!r})")
            if bad_meta:
                raise ValueError(
                    "Contact supervision is enabled but some dataset_roots are not set up for it. "
                    "Every entry in dataset_dirs must declare "
                    f"{label_key!r} in meta/features (and parquet must carry the column), "
                    "otherwise training cannot match the loss definition.\n"
                    "Problems:\n  - " + "\n  - ".join(bad_meta)
                )

        try:
            sample = train_dataset[0]
        except Exception as e:
            raise RuntimeError(
                "Contact supervision is enabled but train_dataset[0] failed while checking "
                f"for {label_key!r}."
            ) from e
        if label_key not in sample:
            raise ValueError(f"Training sample has no {label_key!r}, required by AVTAG.")
        av = getattr(model, "avtag_cfg", None)
        if av is not None:
            t = sample[label_key]
            if not isinstance(t, torch.Tensor):
                t = torch.as_tensor(t)
            if t.numel() == 1:
                raise ValueError(
                    f"{label_key} is scalar in train_dataset[0]; expected a per-step vector aligned "
                    "with the action horizon (contact_label must be in LeRobot delta_timestamps; "
                    "every dataset_dir must declare it in meta/features). "
                    "Without this, AVTAG targets do not match physical time steps."
                )

    def __init__(self, model, train_dataset, val_dataset=None, *, cfg: DictConfig):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.cfg = cfg
        self.output_dir = str(cfg.output_dir)
        self.learning_rate = float(cfg.learning_rate)
        self.weight_decay = float(cfg.weight_decay)
        self.batch_size = int(cfg.batch_size)
        self.num_workers = int(cfg.num_workers)
        self.num_epochs = int(cfg.num_epochs)
        max_steps = cfg.max_steps
        self.max_steps = int(max_steps) if max_steps is not None else None
        self.log_every = int(cfg.log_every)
        self.save_every = int(cfg.save_every)
        self.eval_every = int(cfg.eval_every)
        self.eval_num_inference_steps = int(OmegaConf.select(cfg, "eval_num_inference_steps", default=10))
        self.gradient_accumulation_steps = int(cfg.gradient_accumulation_steps)
        self.max_grad_norm = float(cfg.max_grad_norm)
        self.seed = int(cfg.seed)

        self.resume = cfg.resume
        self.mixed_precision = str(cfg.mixed_precision).strip().lower()
        if self.mixed_precision not in {"no", "fp16", "bf16"}:
            raise ValueError(
                f"Unsupported mixed_precision: {cfg.mixed_precision}. "
                "Expected one of: ['no', 'fp16', 'bf16']."
            )
        self.wandb_enabled = bool(cfg.wandb.enabled)
        self.log_train_action_phys = bool(OmegaConf.select(cfg, "log_train_action_phys", default=True))

        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=self.mixed_precision,
            step_scheduler_with_optimizer=False,
        )

        dsp = getattr(self.accelerator.state, "deepspeed_plugin", None)
        if dsp is not None and getattr(dsp, "deepspeed_config", None) is not None:
            zero_stage = dsp.deepspeed_config.get("zero_optimization", {}).get("stage", "unknown")
        else:
            zero_stage = "n/a"

        logger.info(
            "Accelerate training: distributed_type=%s zero_stage=%s world_size=%d process_index=%d cfg_mixed_precision=%s accelerator_mixed_precision=%s grad_accum=%d grad_clip=%.4f",
            self.accelerator.distributed_type,
            zero_stage,
            self.accelerator.num_processes,
            self.accelerator.process_index,
            self.mixed_precision,
            self.accelerator.mixed_precision,
            self.gradient_accumulation_steps,
            self.max_grad_norm,
        )
        logger.info("using accelerator.device=%s", self.accelerator.device)
        worker_init_fn = set_global_seed(self.seed, get_worker_init_fn=True)
        self._assert_dataset_length_consistent(self.train_dataset, "train_dataset")
        if self.val_dataset is not None:
            self._assert_dataset_length_consistent(self.val_dataset, "val_dataset")
        self._assert_contact_label_data_if_needed(self.model, self.train_dataset)

        self._apply_dit_only_train_mode(self.model)
        trainable_params = list(self.model.dit.parameters())
        proprio_encoder = getattr(self.model, "proprio_encoder", None)
        if proprio_encoder is not None:
            trainable_params.extend(list(proprio_encoder.parameters()))
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.95),
        )

        self.train_loader = self._build_loader(self.train_dataset, worker_init_fn=worker_init_fn)
        total_train_steps = self._estimate_total_train_steps()
        self.max_steps = total_train_steps
        warmup_steps = int(total_train_steps * 0.05)
        self.scheduler = self._build_scheduler(
            scheduler_type=cfg.lr_scheduler_type,
            total_train_steps=total_train_steps,
            warmup_steps=warmup_steps,
        )
        self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0

        self.checkpoint_root = os.path.join(self.output_dir, "checkpoints")
        self.weights_dir = os.path.join(self.checkpoint_root, "weights")
        self.state_dir = os.path.join(self.checkpoint_root, "state")

        self.eval_dir = os.path.join(self.output_dir, "eval")

        ensure_dir(self.output_dir)
        ensure_dir(self.checkpoint_root)
        ensure_dir(self.weights_dir)
        ensure_dir(self.state_dir)
        ensure_dir(self.eval_dir)

        self.model, self.optimizer, self.train_loader, self.scheduler = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.scheduler
        )
        self.optimizer.zero_grad(set_to_none=True)
        _unwrapped = self.accelerator.unwrap_model(self.model)
        _lerobot = getattr(self.train_dataset, "lerobot_dataset", None)
        _processor = getattr(_lerobot, "processor", None) if _lerobot is not None else None
        if hasattr(_unwrapped, "set_action_metrics_processor"):
            if self.log_train_action_phys and _processor is not None:
                _unwrapped.set_action_metrics_processor(_processor)
            else:
                _unwrapped.set_action_metrics_processor(None)
        self.wandb_run = None
        self._init_wandb()
        self._resume_or_load_checkpoint()

        val_size = len(self.val_dataset) if self.val_dataset is not None else len(self.train_dataset)
        logger.info("Train/val dataset size: %d/%d", len(self.train_dataset), val_size)

    @staticmethod
    def _wandb_run_display_name(output_dir: str, cfg_wandb_name) -> str:
        """Use the on-disk run folder name as the W&B run name (task_method_timestamp)."""
        stamp = Path(output_dir).resolve().name
        if stamp:
            return stamp
        if cfg_wandb_name in (None, "null", ""):
            return "run"
        return str(cfg_wandb_name).strip() or "run"

    def _init_wandb(self):
        if not self.wandb_enabled or not self.accelerator.is_main_process:
            return
        try:
            import wandb
        except ImportError as e:
            raise ImportError(
                "wandb logging is enabled in config (`wandb.enabled=true`) but wandb is not installed."
            ) from e

        wandb_name = self._wandb_run_display_name(self.output_dir, OmegaConf.select(self.cfg, "wandb.name", default=None))
        self.wandb_run = wandb.init(
            entity=self.cfg.wandb.workspace,
            project=self.cfg.wandb.project,
            name=wandb_name,
            group=None if self.cfg.wandb.group in (None, "null", "") else str(self.cfg.wandb.group),
            mode=self.cfg.wandb.mode,
            dir=self.output_dir,
        )
        logger.info(
            "Initialized wandb run: workspace=%s project=%s name=%s (cfg wandb.name=%r, output_dir last segment=%s)",
            self.cfg.wandb.workspace,
            self.cfg.wandb.project,
            wandb_name,
            OmegaConf.select(self.cfg, "wandb.name", default=None),
            Path(self.output_dir).resolve().name,
        )

    def _wandb_log(self, payload: dict):
        if self.wandb_run is None:
            return
        self.wandb_run.log(payload, step=self.global_step)

    def _finish_wandb(self):
        if self.wandb_run is None:
            return
        self.wandb_run.finish()
        self.wandb_run = None

    def _build_loader(self, dataset, worker_init_fn=None):
        self.train_sampler = ResumableEpochSampler(
            dataset=dataset,
            seed=self.seed,
            batch_size=self.batch_size,
            num_processes=self.accelerator.num_processes,
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            sampler=self.train_sampler,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=worker_init_fn,
        )

    def _assert_dataset_length_consistent(self, dataset, dataset_name: str):
        if not hasattr(dataset, "__len__"):
            raise TypeError(f"`{dataset_name}` must implement __len__ for rank consistency checks.")

        local_length = len(dataset)
        gathered_lengths = self.accelerator.gather(
            torch.tensor([local_length], device=self.accelerator.device, dtype=torch.int64)
        ).reshape(-1)
        if torch.all(gathered_lengths == gathered_lengths[0]):
            return

        if self.accelerator.is_main_process:
            print(f"[dataset-check] {dataset_name} length mismatch across ranks after initialization:")
            for rank, rank_length in enumerate(gathered_lengths.cpu().tolist()):
                print(f"rank {rank}: {rank_length}")
        self.accelerator.wait_for_everyone()
        raise RuntimeError(
            f"{dataset_name} length mismatch across ranks: {gathered_lengths.cpu().tolist()}"
        )

    def _estimate_total_train_steps(self) -> int:
        if self.max_steps is not None:
            return max(int(self.max_steps), 1)

        if not hasattr(self.train_dataset, "__len__"):
            raise TypeError("`train_dataset` must implement __len__ when `max_steps` is None.")

        num_processes = max(int(self.accelerator.num_processes), 1)
        global_batch_size = max(self.batch_size * num_processes, 1)
        micro_steps_per_epoch = max(ceil(len(self.train_dataset) / global_batch_size), 1)
        opt_steps_per_epoch = max(
            ceil(micro_steps_per_epoch / self.gradient_accumulation_steps),
            1,
        )
        return max(opt_steps_per_epoch * self.num_epochs, 1)

    def _build_scheduler(self, scheduler_type, total_train_steps: int, warmup_steps: int = 0):
        scheduler_type = str(scheduler_type).strip().lower()
        total_train_steps = max(int(total_train_steps), 1)
        warmup_steps = min(max(int(warmup_steps), 0), total_train_steps - 1)

        remaining_steps = max(total_train_steps - warmup_steps, 1)
        if scheduler_type == "cosine":
            main_scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=remaining_steps,
                eta_min=self.learning_rate * 0.01,
            )
        elif scheduler_type == "constant":
            main_scheduler = ConstantLR(self.optimizer, factor=1.0, total_iters=remaining_steps)
        else:
            raise ValueError(
                f"Unsupported lr_scheduler_type: {scheduler_type}. "
                "Expected one of: ['cosine', 'constant']."
            )

        if warmup_steps <= 0:
            return main_scheduler

        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=1.0 / warmup_steps,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        return SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_steps],
        )

    def _estimate_eta(self):
        elapsed = max(time.perf_counter() - self.run_start_time, 1e-6)
        done_steps = max(self.global_step - self.run_start_step, 1)
        steps_per_sec = done_steps / elapsed
        remaining_steps = max(self.max_steps - self.global_step, 0)
        eta_seconds = int(remaining_steps / max(steps_per_sec, 1e-9))
        eta_h, eta_rem = divmod(eta_seconds, 3600)
        eta_m, eta_s = divmod(eta_rem, 60)
        return f"{eta_h:02d}:{eta_m:02d}:{eta_s:02d}", steps_per_sec

    def _resume_or_load_checkpoint(self):
        resume = self.resume
        if not resume:
            return
        resume_path = Path(str(resume))
        if resume_path.is_dir():
            logger.info("Resuming full training state from directory: %s", resume)
            self.load_training_state(str(resume_path))
            return
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume}")
        logger.info("Loading weight checkpoint only: %s", resume)
        self.accelerator.unwrap_model(self.model).load_checkpoint(str(resume_path), optimizer=None)
        logger.warning("Loaded .pt weights only; optimizer/scheduler/step were not restored under ZeRO2.")

    def _set_dit_only_train_mode(self):
        logger.info("Setting DiT to train mode and freezing other model components.")
        model = self.accelerator.unwrap_model(self.model)
        self._apply_dit_only_train_mode(model)

    @staticmethod
    def _apply_dit_only_train_mode(model):
        model.eval()
        model.requires_grad_(False)
        model.dit.train()
        model.dit.requires_grad_(True)
        proprio_encoder = getattr(model, "proprio_encoder", None)
        if proprio_encoder is not None:
            proprio_encoder.train()
            proprio_encoder.requires_grad_(True)

    @staticmethod
    def _to_batched_eval_sample(sample):
        video = sample["video"]
        prompt = sample["prompt"]
        action = sample.get("action", None)
        proprio = sample.get("proprio", None)
        context = sample.get("context", None)
        context_mask = sample.get("context_mask", None)

        if not isinstance(video, torch.Tensor):
            raise TypeError(
                f"Expected tensor video for evaluation, got {type(video)}. "
                "Evaluation now expects `video` with shape [3,T,H,W] or [B,3,T,H,W]."
            )
        if video.ndim == 4:
            video = video.unsqueeze(0)
        if video.ndim != 5:
            raise ValueError(f"Expected video shape [3,T,H,W] or [B,3,T,H,W], got {tuple(video.shape)}")
        num_video_frames = video.shape[2]
        if num_video_frames <= 1:
            raise ValueError(f"`sample['video']` must have at least 2 frames for action evaluation, got {num_video_frames}")

        if isinstance(prompt, str):
            prompt = [prompt]
        elif isinstance(prompt, tuple):
            prompt = list(prompt)
        elif not isinstance(prompt, list):
            raise TypeError(f"Expected prompt type str/list[str], got {type(prompt)}")
        if len(prompt) != video.shape[0]:
            raise ValueError(f"Prompt batch mismatch: len(prompt)={len(prompt)} vs video batch={video.shape[0]}")

        action_horizon = None
        action = None
        if "action" in sample:
            action = sample["action"]
            if not isinstance(action, torch.Tensor):
                raise TypeError(
                    f"`sample['action']` must be a torch.Tensor, got {type(action)}"
                )
            if action.ndim == 2:
                action = action.unsqueeze(0)
            if action.ndim != 3:
                raise ValueError(f"`sample['action']` must be 3D [B, T, a_dim], got shape {tuple(action.shape)}")
            if action.shape[1] % (num_video_frames - 1) != 0:
                raise ValueError(f"`sample['action']` temporal dimension must be divisible by video frames-1={num_video_frames - 1}, got {action.shape[1]}")
            action_horizon = int(action.shape[1])

        proprio = None
        if "proprio" in sample:
            proprio = sample["proprio"]
            if not isinstance(proprio, torch.Tensor):
                raise TypeError(f"`sample['proprio']` must be a torch.Tensor, got {type(proprio)}")
            if proprio.ndim == 2:
                proprio = proprio.unsqueeze(0)
            if proprio.ndim != 3:
                raise ValueError(f"`sample['proprio']` must be 3D [B, T, d], got shape {tuple(proprio.shape)}")

        if context is not None or context_mask is not None:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must both exist in eval sample.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )

        out = {
            "video": video,
            "prompt": prompt,
            "action": action,
            "proprio": proprio,
            "context": context,
            "context_mask": context_mask,
            "action_horizon": action_horizon,
        }
        tactile_deform_volume = sample.get("tactile_deform_volume", None)
        tactile_is_pad = sample.get("tactile_is_pad", None)
        if tactile_deform_volume is not None:
            if not isinstance(tactile_deform_volume, torch.Tensor):
                raise TypeError(
                    f"Expected tensor tactile_deform_volume for evaluation, got {type(tactile_deform_volume)}."
                )
            if tactile_deform_volume.ndim == 4:
                tactile_deform_volume = tactile_deform_volume.unsqueeze(0)
            if tactile_deform_volume.ndim != 5:
                raise ValueError(
                    f"Expected tactile_deform_volume [6,T,H,W] or [B,6,T,H,W], got {tuple(tactile_deform_volume.shape)}"
                )
            out["tactile_deform_volume"] = tactile_deform_volume
        if tactile_is_pad is not None:
            if not isinstance(tactile_is_pad, torch.Tensor):
                raise TypeError(f"`tactile_is_pad` must be a torch.Tensor, got {type(tactile_is_pad)}")
            if tactile_is_pad.ndim == 1:
                tactile_is_pad = tactile_is_pad.unsqueeze(0)
            out["tactile_is_pad"] = tactile_is_pad
        if "contact_label" in sample:
            out["contact_label"] = sample["contact_label"]
        if "action_is_pad" in sample:
            action_is_pad = sample["action_is_pad"]
            if isinstance(action_is_pad, torch.Tensor) and action_is_pad.ndim == 1:
                action_is_pad = action_is_pad.unsqueeze(0)
            out["action_is_pad"] = action_is_pad
        return out

    @torch.no_grad()
    def evaluate(self):
        if self.val_dataset is None:
            return None

        model = self.accelerator.unwrap_model(self.model)
        was_dit_training = model.dit.training
        model.eval()

        rng = torch.Generator(device="cpu").manual_seed(self.global_step + self.accelerator.process_index)
        eval_index = torch.randint(0, len(self.val_dataset), (1,), generator=rng).item()
        sample = self._to_batched_eval_sample(self.val_dataset[eval_index])
        has_tac_deform = "tactile_deform_volume" in sample

        model._trainer_global_step = int(self.global_step)
        with self.accelerator.autocast():
            val_loss, _ = model.training_loss(sample)
            val_loss_f = float(val_loss.detach().float().item())

        prompt = sample["prompt"][0]
        video0 = sample["video"][0]
        action = sample["action"][0] if "action" in sample and sample["action"] is not None else None
        proprio_infer = (
            sample["proprio"][0, 0] if "proprio" in sample and sample["proprio"] is not None else None
        )
        input_image = video0[:, 0].unsqueeze(0)
        _, num_frames, _, _ = video0.shape

        infer_kwargs = {
            "input_image": input_image,
            "num_frames": num_frames,
            "action": action,
            "action_horizon": sample["action_horizon"],
            "proprio": proprio_infer,
            "text_cfg_scale": 1.0,
            "action_cfg_scale": 1.0,
            "num_inference_steps": self.eval_num_inference_steps,
            "seed": 42,
            "tiled": False,
        }
        if sample.get("context") is not None:
            infer_kwargs["prompt"] = None
            infer_kwargs["context"] = sample["context"][0]
            infer_kwargs["context_mask"] = sample["context_mask"][0]
        else:
            infer_kwargs["prompt"] = prompt
        if has_tac_deform:
            infer_kwargs["input_tactile_deform_volume"] = sample["tactile_deform_volume"]

        pred = model.infer(**infer_kwargs)

        pred_video = pred["video"]
        pred_action = pred.get("action", None)
        pred_video_tensor = pil_frames_to_video_tensor(pred_video)
        gt_video_tensor = ((video0.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5).contiguous()
        if pred_video_tensor.shape != gt_video_tensor.shape:
            raise ValueError(
                "Eval infer prediction/GT shape mismatch: "
                f"pred={tuple(pred_video_tensor.shape)} vs gt={tuple(gt_video_tensor.shape)}"
            )
        psnr_rg = video_psnr(pred=pred_video_tensor, target=gt_video_tensor)

        action_l1 = None
        action_l2 = None
        if action is not None and pred_action is not None:
            if sample.get("proprio") is None:
                raise ValueError("Eval sample must contain `proprio` for action denormalization.")
            processor = self.val_dataset.lerobot_dataset.processor
            pred_bt = pred_action.unsqueeze(0) if pred_action.ndim == 2 else pred_action
            gt_bt = action.unsqueeze(0) if action.ndim == 2 else action
            action_l1, action_l2 = physical_action_l1_l2_denorm(
                processor,
                pred_bt,
                gt_bt,
                sample["proprio"],
                sample.get("action_is_pad"),
            )

        tac_deform_l2 = None
        tac_deform_cos = None
        if has_tac_deform:
            pred_vol = pred.get("tactile_deform_volume")
            if pred_vol is not None:
                n_obs = int(OmegaConf.select(self.cfg, "tac_deform_eval.n_obs_steps_real", default=1))
                pred_np = tactile_deform_volume_to_eval_np(pred_vol)
                gt_np = tactile_deform_volume_to_eval_np(sample["tactile_deform_volume"][0])
                tac_deform_l2 = compute_tac_deform_l2(pred_np, gt_np, n_obs_steps=n_obs)
                tac_deform_cos = compute_tac_deform_cos(pred_np, gt_np, n_obs_steps=n_obs)
            save_tac_deform_quiver_eval_video(
                sample=sample,
                pred=pred,
                eval_dir=self.eval_dir,
                global_step=self.global_step,
                process_index=self.accelerator.process_index,
            )

        wrist_strip = eval_strip_cat_horizontal(
            [pred_video_tensor, gt_video_tensor],
            gap_px=4,
        )
        wrist_dir = os.path.join(self.eval_dir, "wrist")
        ensure_dir(wrist_dir)
        col_labels = ("Prediction", "GT")
        wrist_frames = []
        for t in range(wrist_strip.shape[1]):
            frame = (wrist_strip[:, t].permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)
            wrist_frames.append(
                pil_add_eval_header(
                    Image.fromarray(frame),
                    title="Visual",
                    col_labels=col_labels,
                )
            )
        video_path = os.path.join(
            wrist_dir,
            f"step_{self.global_step:06d}_rank_{self.accelerator.process_index:03d}.mp4",
        )
        save_mp4(wrist_frames, video_path, fps=8)

        nan = float("nan")
        local_metrics = torch.tensor(
            [
                val_loss_f,
                float(psnr_rg),
                float(action_l1) if action_l1 is not None else nan,
                float(action_l2) if action_l2 is not None else nan,
                float(tac_deform_l2) if tac_deform_l2 is not None else nan,
                float(tac_deform_cos) if tac_deform_cos is not None else nan,
            ],
            device=self.accelerator.device,
            dtype=torch.float32,
        ).unsqueeze(0)
        gathered = self.accelerator.gather_for_metrics(local_metrics)
        result = {
            "val_loss": float(gathered[:, 0].mean().item()),
            "psnr_rg": float(torch.nanmean(gathered[:, 1]).item()),
        }
        action_l1_mean = torch.nanmean(gathered[:, 2])
        action_l2_mean = torch.nanmean(gathered[:, 3])
        tac_l2_mean = torch.nanmean(gathered[:, 4])
        tac_cos_mean = torch.nanmean(gathered[:, 5])
        if action_l1 is not None and action_l1_mean == action_l1_mean:
            result["action_l1"] = float(action_l1_mean.item())
        if action_l2 is not None and action_l2_mean == action_l2_mean:
            result["action_l2"] = float(action_l2_mean.item())
        if tac_deform_l2 is not None and tac_l2_mean == tac_l2_mean:
            result["tac_deform_l2"] = float(tac_l2_mean.item())
        if tac_deform_cos is not None and tac_cos_mean == tac_cos_mean:
            result["tac_deform_cos"] = float(tac_cos_mean.item())

        if was_dit_training:
            self._set_dit_only_train_mode()
        return result

    def _save_weights_checkpoint(self, step_tag: str):
        model = self.accelerator.unwrap_model(self.model)
        ckpt_path = os.path.join(self.weights_dir, f"{step_tag}.pt")
        model.save_checkpoint(ckpt_path, optimizer=None, step=self.global_step)
        return ckpt_path

    def _save_trainer_state(self, state_path: str):
        state_file = os.path.join(state_path, "trainer_state.json")
        payload = {
            "global_step": int(self.global_step),
            "epoch": int(self.epoch),
            "batch_in_epoch": int(self.batch_in_epoch),
        }
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=True, indent=2)

    def save_checkpoint(self):
        step_tag = f"step_{self.global_step:06d}"

        self.accelerator.wait_for_everyone()
        ckpt_path = None
        if self.accelerator.is_main_process:
            ckpt_path = self._save_weights_checkpoint(step_tag=step_tag)
        self.accelerator.wait_for_everyone()

        state_path = os.path.join(self.state_dir, step_tag)
        ensure_dir(state_path)
        self.accelerator.save_state(output_dir=state_path)
        if self.accelerator.is_main_process:
            self._save_trainer_state(state_path)
        self.accelerator.wait_for_everyone()

        return {"weights_path": ckpt_path, "state_path": state_path}

    def load_training_state(self, state_dir: str):
        self.accelerator.load_state(input_dir=state_dir)
        state_file = Path(state_dir) / "trainer_state.json"
        if state_file.exists():
            with open(state_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self.global_step = int(payload["global_step"])

            if "epoch" in payload and "batch_in_epoch" in payload:
                self.epoch = int(payload["epoch"])
                self.batch_in_epoch = int(payload["batch_in_epoch"])
                self.train_sampler.set_epoch_offset(self.epoch)
                self.train_sampler.set_resume_batch_offset(self.batch_in_epoch)
                logger.info(
                    "Restored dataloader progress: epoch=%d batch_in_epoch=%d sample_offset=%d",
                    self.epoch,
                    self.batch_in_epoch,
                    self.batch_in_epoch * self.batch_size * self.accelerator.num_processes,
                )
            else:
                self.epoch = 0
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                logger.warning(
                    "State file does not contain `epoch`/`batch_in_epoch`; "
                    "optimizer/scheduler were restored, but dataloader progress resume is skipped."
                )
            self.accelerator.wait_for_everyone()
            return

        match = re.search(r"step[_-](\d+)$", str(state_dir).rstrip("/"))
        if match:
            self.global_step = int(match.group(1))
        else:
            self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0
        self.train_sampler.clear_resume_batch_offset()
        self.accelerator.wait_for_everyone()
        logger.info("Loaded accelerate training state from %s at step=%d", state_dir, self.global_step)
        logger.warning(
            "State file `%s` is missing; dataloader progress resume is skipped.",
            state_file,
        )

    def train(self):
        self._set_dit_only_train_mode()

        unwrapped_model = self.accelerator.unwrap_model(self.model)

        if self.max_steps is None:
            raise ValueError("`max_steps` must be set before entering the while-step training loop.")

        logger.info("Starting training with max_steps=%d.", self.max_steps)
        data_iter = iter(self.train_loader)
        self.run_start_step = self.global_step
        self.run_start_time = time.perf_counter()

        while self.global_step < self.max_steps:
            try:
                sample = next(data_iter)
                self.batch_in_epoch += 1
            except StopIteration:
                self.epoch += 1
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                data_iter = iter(self.train_loader)
                continue

            with self.accelerator.accumulate(self.model):
                train_model = self.model if hasattr(self.model, "training_loss") else self.accelerator.unwrap_model(self.model)
                train_model._trainer_global_step = int(self.global_step)

                with self.accelerator.autocast():
                    loss, loss_dict = train_model.training_loss(sample)
                self.accelerator.backward(loss)

                if self.accelerator.sync_gradients:
                    grad_norm = self.accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    if not self.accelerator.optimizer_step_was_skipped:
                        self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1
                    global_loss = float(
                        self.accelerator.gather(loss.detach().float().reshape(1)).mean().item()
                    )
                    global_loss_metrics = {}
                    for key, value in loss_dict.items():
                        metric_tensor = torch.tensor(float(value), device=loss.device, dtype=torch.float32).reshape(1)
                        global_loss_metrics[key] = float(
                            self.accelerator.gather(metric_tensor).mean().item()
                        )
                    grad_norm_tensor = torch.tensor(grad_norm, device=loss.device, dtype=torch.float32)
                    global_grad_norm = float(self.accelerator.gather(grad_norm_tensor).mean().item())

                    current_lr = float(self.optimizer.param_groups[0]["lr"])

                    if self.log_every > 0 and self.global_step % self.log_every == 0 and self.accelerator.is_main_process:
                        eta_str, steps_per_sec = self._estimate_eta()
                        description = "[train] epoch=%d step=%d/%d loss=%.4f " % (
                            self.epoch,
                            self.global_step,
                            self.max_steps,
                            global_loss,
                        )
                        if global_loss_metrics:
                            detail_str = " ".join([f"{k}={v:.4f}" for k, v in sorted(global_loss_metrics.items())])
                            description += detail_str + " "
                        description += "lr=%.2e speed=%.2f step/s, %.2f samples/s eta=%s" % (
                            current_lr,
                            steps_per_sec,
                            steps_per_sec * self.batch_size * self.accelerator.num_processes,
                            eta_str,
                        )
                        logger.info(description)

                        wandb_payload = {
                            "train/loss": global_loss,
                            "train/grad_norm": global_grad_norm,
                            "train/lr": current_lr,
                            "performance/steps_per_sec": steps_per_sec,
                            "performance/samples_per_sec": steps_per_sec * self.batch_size * self.accelerator.num_processes,
                        }
                        for key, value in global_loss_metrics.items():
                            wandb_payload[f"train/{key}"] = value
                        self._wandb_log(wandb_payload)

                    if (
                        self.eval_every > 0
                        and self.val_dataset is not None
                        and self.global_step % self.eval_every == 0
                    ):
                        metrics = self.evaluate()
                        self.accelerator.wait_for_everyone()
                        if metrics is not None and self.accelerator.is_main_process:
                            description = "[eval] step=%d val_loss=%.4f psnr_rg=%.4f" % (
                                self.global_step,
                                metrics["val_loss"],
                                metrics["psnr_rg"],
                            )
                            if "action_l1" in metrics:
                                description += " action_l1=%.4f" % metrics["action_l1"]
                            if "action_l2" in metrics:
                                description += " action_l2=%.4f" % metrics["action_l2"]
                            if "tac_deform_l2" in metrics:
                                description += " tac_deform_l2=%.6f" % metrics["tac_deform_l2"]
                            if "tac_deform_cos" in metrics:
                                description += " tac_deform_cos=%.4f" % metrics["tac_deform_cos"]
                            logger.info(description)
                            eval_payload = {
                                "eval/val_loss": float(metrics["val_loss"]),
                                "eval/psnr_rg": float(metrics["psnr_rg"]),
                            }
                            if "action_l1" in metrics:
                                eval_payload["eval/action_l1"] = float(metrics["action_l1"])
                            if "action_l2" in metrics:
                                eval_payload["eval/action_l2"] = float(metrics["action_l2"])
                            if "tac_deform_l2" in metrics:
                                eval_payload["eval/tac_deform/l2"] = float(metrics["tac_deform_l2"])
                            if "tac_deform_cos" in metrics:
                                eval_payload["eval/tac_deform/cos"] = float(metrics["tac_deform_cos"])
                            self._wandb_log(eval_payload)

                    if self.save_every > 0 and self.global_step % self.save_every == 0:
                        ckpt_info = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[ckpt] step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )

                    if self.global_step >= self.max_steps:
                        ckpt_info = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[done] max_steps reached step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )
                        return

        ckpt_info = self.save_checkpoint()
        if self.accelerator.is_main_process:
            logger.info(
                "[done] training finished step=%d weights=%s state=%s",
                self.global_step,
                ckpt_info["weights_path"],
                ckpt_info["state_path"],
            )
