import torch
import numpy as np
from pathlib import Path
from typing import List, Literal, Dict, Optional, Any, DefaultDict

from tqdm import tqdm
from .lerobot.lerobot_dataset import LeRobotDatasetMetadata, MultiLeRobotDataset

from concurrent.futures import ThreadPoolExecutor, as_completed
import traceback
from vtwam.utils.logging_config import get_logger
from .processors.vtwam_processor import VTWAMProcessor

logger = get_logger(__name__)

MAX_GETITEM_ATTEMPT = 5

class BaseLerobotDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_dirs: List[str],

        shape_meta: Dict[str, Any],
        action_size: int = 1,
        past_action_size: int = 0,
        obs_size: int = 1,
        past_obs_size: int = 0,

        val_set_proportion: float = 0.05,
        is_training_set: bool = False,
        seed: int = 42,

        global_sample_stride: int = 1,
        max_episodes_per_dataset: Optional[List[Optional[int]]] = None,
        max_episodes_per_dataset_by_name: Optional[Dict[str, Optional[int]]] = None,
    ):
        assert len(dataset_dirs) > 0, "At least one dataset directory is required"
        assert past_action_size == 0
        assert past_obs_size == 0
        assert action_size == obs_size - 1, "In this dataset, action_size should be obs_size - 1"

        self.dataset_dirs = dataset_dirs
        self.shape_meta = shape_meta
        self.action_size = action_size
        self.past_action_size = past_action_size
        self.obs_size = obs_size
        self.processor = None
        metas = []
        for ds_dir in dataset_dirs:
            ds_root = Path(ds_dir)
            repo_id = ds_dir
            meta = LeRobotDatasetMetadata(repo_id=repo_id, root=ds_root)
            metas.append(meta)

        fps_list = [m.fps for m in metas]
        assert len(set(fps_list)) == 1, f"All dataset_dirs must have the same fps, got {fps_list}"
        fps = fps_list[0]

        self.global_sample_stride = global_sample_stride
        self.max_episodes_per_dataset = max_episodes_per_dataset
        self.max_episodes_per_dataset_by_name = max_episodes_per_dataset_by_name

        if self.max_episodes_per_dataset is not None:
            if len(self.max_episodes_per_dataset) != len(self.dataset_dirs):
                raise ValueError(
                    "`max_episodes_per_dataset` must align with `dataset_dirs`: "
                    f"got len(max_episodes_per_dataset)={len(self.max_episodes_per_dataset)} "
                    f"vs len(dataset_dirs)={len(self.dataset_dirs)}."
                )
        if self.max_episodes_per_dataset is not None and self.max_episodes_per_dataset_by_name is not None:
            raise ValueError(
                "Use only one of `max_episodes_per_dataset` or `max_episodes_per_dataset_by_name`, not both."
            )

        self.val_set_proportion = val_set_proportion
        self.is_training_set = is_training_set

        self.image_meta = shape_meta["images"]
        self.state_meta = shape_meta["state"]
        self.action_meta = shape_meta["action"]
        raw_td = shape_meta.get("tactile_deform")
        if raw_td is None:
            self.tactile_deform_meta: list[Dict[str, Any]] = []
        elif isinstance(raw_td, (list, tuple)):
            self.tactile_deform_meta = list(raw_td)
        else:
            raise TypeError("`shape_meta['tactile_deform']` must be a list of dicts or omitted, " f"got {type(raw_td)}")

        def _set_lerobot_key(meta: Dict[str, Any], default_key: str) -> None:
            """Allow optional shape_meta['lerobot_key'] to override dataset-specific field names."""
            lk = meta.get("lerobot_key", None)
            if lk is not None and str(lk).strip() != "":
                meta["lerobot_key"] = str(lk).strip()
            else:
                meta["lerobot_key"] = default_key

        delta_timestamps = {}
        for meta in self.image_meta:
            key = meta["key"]
            default_k = f"observation.images.{key}" if key != "default" else "observation.images"
            _set_lerobot_key(meta, default_k)
            delta_timestamps[meta["lerobot_key"]] = [
                (t * global_sample_stride) / fps for t in range(-past_obs_size, -past_obs_size + obs_size)
            ]

        for meta in self.tactile_deform_meta:
            key = meta["key"]
            default_k = f"observation.{key}_deform"
            _set_lerobot_key(meta, default_k)
            delta_timestamps[meta["lerobot_key"]] = [
                (t * global_sample_stride) / fps for t in range(-past_obs_size, -past_obs_size + obs_size)
            ]

        for meta in self.state_meta:
            key = meta["key"]
            default_k = f"observation.state.{key}" if key != "default" else "observation.state"
            _set_lerobot_key(meta, default_k)
            delta_timestamps[meta["lerobot_key"]] = [
                (t * global_sample_stride) / fps for t in range(-past_obs_size, -past_obs_size + obs_size)
            ]

        for meta in self.action_meta:
            key = meta["key"]
            default_k = f"action.{key}" if key != "default" else "action"
            _set_lerobot_key(meta, default_k)
            delta_timestamps[meta["lerobot_key"]] = [(t * global_sample_stride) / fps for t in range(-past_action_size, -past_action_size + action_size)]

        has_contact_meta = ["contact_label" in m.features for m in metas]
        if all(has_contact_meta):
            delta_timestamps["contact_label"] = [
                (t * global_sample_stride) / fps
                for t in range(-past_action_size, -past_action_size + action_size)
            ]
        elif any(has_contact_meta):
            missing_names = [
                Path(self.dataset_dirs[i]).name for i, ok in enumerate(has_contact_meta) if not ok
            ]
            logger.warning(
                "contact_label not in delta_timestamps: not every dataset declares it in "
                "meta/features (%s lack it). Batches may omit this key (LeRobot intersection) "
                "or use anchor-only labels — disable contact losses or align all dataset_dirs.",
                missing_names,
            )

        episodes = {}
        per_dataset_cap: dict[str, int] = {}
        per_dataset_total: dict[str, int] = {}
        ds_basename_by_repo_id: dict[str, str] = {}

        if self.max_episodes_per_dataset_by_name is not None:
            basenames = [Path(ds).name for ds in self.dataset_dirs]
            if len(set(basenames)) != len(basenames):
                raise ValueError(
                    "Duplicate dataset basenames detected in `dataset_dirs`; "
                    "cannot use `max_episodes_per_dataset_by_name` safely. "
                    "Please use `max_episodes_per_dataset` list mode instead."
                )
            expected = set(basenames)
            provided = set(self.max_episodes_per_dataset_by_name.keys())
            missing = sorted(expected - provided)
            extra = sorted(provided - expected)
            if missing or extra:
                raise ValueError(
                    "`max_episodes_per_dataset_by_name` keys must exactly match dataset dir basenames. "
                    f"missing={missing}, extra={extra}"
                )

        for i, meta in enumerate(metas):
            ds_basename = Path(self.dataset_dirs[i]).name
            ds_basename_by_repo_id[meta.repo_id] = ds_basename
            per_dataset_total[meta.repo_id] = int(meta.total_episodes)
            cap = meta.total_episodes
            if self.max_episodes_per_dataset is not None:
                raw_cap = self.max_episodes_per_dataset[i]
                if raw_cap is not None:
                    if int(raw_cap) <= 0:
                        raise ValueError(
                            f"max_episodes_per_dataset[{i}] must be a positive integer or null, "
                            f"got {raw_cap!r} for dataset {meta.repo_id}."
                        )
                    cap = min(int(raw_cap), int(meta.total_episodes))
            elif self.max_episodes_per_dataset_by_name is not None:
                raw_cap = self.max_episodes_per_dataset_by_name[ds_basename]
                if raw_cap is not None:
                    if int(raw_cap) <= 0:
                        raise ValueError(
                            "`max_episodes_per_dataset_by_name` values must be positive integers or null, "
                            f"got {raw_cap!r} for key {ds_basename!r}."
                        )
                    cap = min(int(raw_cap), int(meta.total_episodes))
            per_dataset_cap[meta.repo_id] = int(cap)

        if val_set_proportion < 1e-6:
            for meta in metas:
                cap = per_dataset_cap[meta.repo_id]
                episodes.update({meta.repo_id: list(range(cap))})
        else:
            for meta in metas:
                total = per_dataset_cap[meta.repo_id]
                split_idx = int(total * (1 - val_set_proportion))
                episode_indices = list(range(total))
                rng = np.random.default_rng(seed)
                rng.shuffle(episode_indices)
                if self.is_training_set:
                    episodes.update({meta.repo_id: [episode_indices[i] for i in range(split_idx)]})
                else:
                    episodes.update({meta.repo_id: [episode_indices[i] for i in range(split_idx, total)]})

        split_name = "train" if self.is_training_set else "val"
        logger.info("Dataset episode usage summary (%s split):", split_name)
        for meta in metas:
            repo_id = meta.repo_id
            used_n = len(episodes[repo_id])
            total_n = per_dataset_total[repo_id]
            cap_n = per_dataset_cap[repo_id]
            ds_basename = ds_basename_by_repo_id[repo_id]
            logger.info(
                "  - %s | total=%d | cap=%d | used_%s=%d",
                ds_basename,
                total_n,
                cap_n,
                split_name,
                used_n,
            )

        self.multi_dataset = MultiLeRobotDataset(
            dataset_dirs=self.dataset_dirs,
            episodes=episodes,
            delta_timestamps=delta_timestamps,
        )

        episode_data_index = []
        end_index = 0
        for dataset in self.multi_dataset._datasets:
            multi_episode_data_index = {
                "from": dataset.episode_data_index["from"] + end_index,
                "to": dataset.episode_data_index["to"] + end_index,
            }
            episode_data_index.append(multi_episode_data_index)
            end_index = multi_episode_data_index["to"][-1]

        self.episode_data_index = {
            "from": torch.cat([dataset["from"] for dataset in episode_data_index]),
            "to": torch.cat([dataset["to"] for dataset in episode_data_index]),
        }

    def _get_action(self, meta, lerobot_sample) -> torch.Tensor:
        key, lerobot_key, raw_shape = meta["key"], meta["lerobot_key"], meta["raw_shape"]
        action: torch.Tensor = lerobot_sample[lerobot_key]
        if action.ndim == 1:
            action = action.unsqueeze(-1)
        assert action.shape[-1] == raw_shape, f"Action '{key}' shape {action.shape[-1]} mismatch with meta {raw_shape}."
        return action

    def _get_state(self, meta, lerobot_sample) -> torch.Tensor:
        key, lerobot_key, raw_shape = meta["key"], meta["lerobot_key"], meta["raw_shape"]
        state: torch.Tensor = lerobot_sample[lerobot_key]
        if state.ndim == 1:
            state = state.unsqueeze(-1)
        assert state.shape[-1] == raw_shape, f"State '{key}' shape {state.shape[-1]} mismatch with meta {raw_shape}."
        return state

    def _get_image(self, meta, lerobot_sample) -> torch.Tensor:
        key, lerobot_key, raw_shape = meta["key"], meta["lerobot_key"], meta["raw_shape"]
        image: torch.Tensor = lerobot_sample[lerobot_key]
        if image.ndim == 3:
            image = image.unsqueeze(0)
        image = (image * 255).to(torch.uint8)
        return image

    def _get_tactile_deform(self, meta, lerobot_sample) -> torch.Tensor:
        key, lerobot_key, raw_shape = meta["key"], meta["lerobot_key"], meta["raw_shape"]
        arr: torch.Tensor = lerobot_sample[lerobot_key]
        if arr.ndim == 2:
            arr = arr.unsqueeze(0)
        if not isinstance(raw_shape, (list, tuple)) or len(raw_shape) != 2:
            raise ValueError(
                f"tactile_deform meta '{key}' expects raw_shape [N, C] (e.g. [700, 3]), got {raw_shape!r}"
            )
        n_exp, c_exp = int(raw_shape[0]), int(raw_shape[1])
        if int(arr.shape[-2]) != n_exp or int(arr.shape[-1]) != c_exp:
            raise ValueError(
                f"tactile_deform '{key}' shape {tuple(arr.shape)} mismatch raw_shape [{n_exp}, {c_exp}]"
            )
        return arr.float()

    def _split_lerobot_sample(self, lerobot_sample) -> Dict[str, Any]:
        return lerobot_sample

    def _get_episode_data(self, episode_idx):
        lerobot_sample = self.multi_dataset.get_episode_data(episode_idx)
        lerobot_sample = self._split_lerobot_sample(lerobot_sample)
        state, action = {}, {}
        for meta in self.state_meta:
            s = self._get_state(meta, lerobot_sample)
            state[meta["key"]] = s.unsqueeze(1).float()
        for meta in self.action_meta:
            a = self._get_action(meta, lerobot_sample)
            a = sliding_window_with_replication(a, self.action_size)
            action[meta["key"]] = a.float()
        return {"action": action, "state": state}

    def _set_return_images(self, flag: bool):
        self.return_images = flag
        self.multi_dataset.set_during_training(flag)

    def __len__(self):
        return self.multi_dataset.num_frames

    def _get_additional_data(self, sample, lerobot_sample):
        return sample

    def __getitem__(self, idx):
        if idx >= len(self):
            raise IndexError(f"Index {idx} out of bounds {len(self)}.")

        sample_idx = idx
        attempt = 0
        last_exception: Optional[Exception] = None
        while attempt < MAX_GETITEM_ATTEMPT:
            try:
                lerobot_sample = self.multi_dataset[sample_idx]
                lerobot_sample = self._split_lerobot_sample(lerobot_sample)
                break
            except Exception as err:
                attempt += 1
                last_exception = err
                logger.warning(
                    f"Error loading sample {sample_idx} (attempt {attempt}). "
                    "Retrying with a random index. "
                    f"Error: {err}"
                )
                sample_idx = np.random.randint(len(self))
                print(traceback.format_exc())
        else:
            raise RuntimeError(
                f"Failed to load a valid sample after {MAX_GETITEM_ATTEMPT} attempts "
                f"for index {idx}."
            ) from last_exception

        sample = {
            "idx": sample_idx,
            "task": lerobot_sample["task"],
            "action": {},
            "state": {},
            "images": {},
        }
        for meta in self.state_meta:
            sample["state"][meta["key"]] = self._get_state(meta, lerobot_sample)

        for meta in self.action_meta:
            sample["action"][meta["key"]] = self._get_action(meta, lerobot_sample)

        for meta in self.image_meta:
            sample["images"][meta["key"]] = self._get_image(meta, lerobot_sample)

        if self.tactile_deform_meta:
            sample["tactile_deform"] = {}
            for meta in self.tactile_deform_meta:
                sample["tactile_deform"][meta["key"]] = self._get_tactile_deform(meta, lerobot_sample)

        sample["action_is_pad"] = lerobot_sample[f"{self.action_meta[0]['lerobot_key']}_is_pad"]
        sample["state_is_pad"] = lerobot_sample[f"{self.state_meta[0]['lerobot_key']}_is_pad"]
        sample["image_is_pad"] = lerobot_sample[f"{self.image_meta[0]['lerobot_key']}_is_pad"]

        sample = self._get_additional_data(sample, lerobot_sample)

        for key in lerobot_sample:
            if key not in sample and "observation" not in key and "action" not in key:
                sample[key] = lerobot_sample[key]

        if self.processor is not None:
            sample = self.processor.preprocess(sample)

        return sample

    def set_processor(self, processor: VTWAMProcessor):
        """Set processor instance from external initialization."""
        self.processor = processor
        if self.is_training_set:
            self.processor.train()
        else:
            self.processor.eval()
        return self

    def get_dataset_stats(self, preprocessor: VTWAMProcessor):
        state_min = DefaultDict(list)
        state_max = DefaultDict(list)
        state_mean = DefaultDict(list)
        state_var = DefaultDict(list)
        state_q01 = DefaultDict(list)
        state_q99 = DefaultDict(list)

        action_min = DefaultDict(list)
        action_max = DefaultDict(list)
        action_mean = DefaultDict(list)
        action_var = DefaultDict(list)
        action_q01 = DefaultDict(list)
        action_q99 = DefaultDict(list)

        episodes_num = self.multi_dataset.num_episodes

        def process_episode(episode_idx):
            batch = self._get_episode_data(episode_idx)
            batch = preprocessor.action_state_transform(batch)
            return batch

        multi_thread = True
        if not multi_thread:
            for episode_idx in tqdm(range(episodes_num), desc="Iterating dataset to get normalization"):
                batch = process_episode(episode_idx)
                for meta in self.state_meta:
                    key = meta["key"]
                    cur_state: torch.Tensor = batch["state"][key]
                    state_min[key].append(cur_state.amin(0))
                    state_max[key].append(cur_state.amax(0))
                    state_mean[key].append(cur_state.mean(0))
                    state_var[key].append(cur_state.var(0))
                    state_q01[key].append(torch.quantile(cur_state, 0.01, dim=0, keepdim=False))
                    state_q99[key].append(torch.quantile(cur_state, 0.99, dim=0, keepdim=False))
                for meta in self.action_meta:
                    key = meta["key"]
                    cur_action: torch.Tensor = batch["action"][key]
                    action_min[key].append(cur_action.amin(0))
                    action_max[key].append(cur_action.amax(0))
                    action_mean[key].append(cur_action.mean(0))
                    action_var[key].append(cur_action.var(0))
                    action_q01[key].append(torch.quantile(cur_action, 0.01, dim=0, keepdim=False))
                    action_q99[key].append(torch.quantile(cur_action, 0.99, dim=0, keepdim=False))

        else:
            with ThreadPoolExecutor() as executor:
                futures = [executor.submit(process_episode, num) for num in range(episodes_num)]

                for future in tqdm(as_completed(futures), total=episodes_num, desc="Iterating dataset to get normalization"):
                    try:
                        batch = future.result()
                        for meta in self.state_meta:
                            key = meta["key"]
                            cur_state: torch.Tensor = batch["state"][key]
                            state_min[key].append(cur_state.amin(0))
                            state_max[key].append(cur_state.amax(0))
                            state_mean[key].append(cur_state.mean(0))
                            state_var[key].append(cur_state.var(0))
                            state_q01[key].append(torch.quantile(cur_state, 0.01, dim=0, keepdim=False))
                            state_q99[key].append(torch.quantile(cur_state, 0.99, dim=0, keepdim=False))

                        for meta in self.action_meta:
                            key = meta["key"]
                            cur_action: torch.Tensor = batch["action"][key]
                            action_min[key].append(cur_action.amin(0))
                            action_max[key].append(cur_action.amax(0))
                            action_mean[key].append(cur_action.mean(0))
                            action_var[key].append(cur_action.var(0))
                            action_q01[key].append(torch.quantile(cur_action, 0.01, dim=0, keepdim=False))
                            action_q99[key].append(torch.quantile(cur_action, 0.99, dim=0, keepdim=False))

                    except Exception as e:
                        logger.error(f"Error processing episode: {e}")
                        print(traceback.format_exc())
                        raise e

        def get_mean_std(means, vars):
            means = torch.stack(means)
            vars = torch.stack(vars)
            stepwise_mean = means.mean(0)
            stepwise_std = (vars + (means - stepwise_mean) ** 2).mean(0).sqrt()
            global_mean = means.mean((0, 1))
            global_std = (vars + (means - global_mean) ** 2).mean((0, 1)).sqrt()
            return stepwise_mean, stepwise_std, global_mean, global_std

        stats = {"state": DefaultDict(dict), "action": DefaultDict(dict), "num_episodes": episodes_num, "num_transition": self.multi_dataset.num_frames}
        for meta in self.state_meta:
            key = meta["key"]
            stats["state"][key]["stepwise_min"] = torch.stack(state_min[key]).amin(0)
            stats["state"][key]["stepwise_max"] = torch.stack(state_max[key]).amax(0)
            stats["state"][key]["global_min"] = stats["state"][key]["stepwise_min"].amin(0)
            stats["state"][key]["global_max"] = stats["state"][key]["stepwise_max"].amax(0)
            stats["state"][key]["stepwise_q01"] = torch.stack(state_q01[key]).amin(0)
            stats["state"][key]["stepwise_q99"] = torch.stack(state_q99[key]).amax(0)
            stats["state"][key]["global_q01"] = stats["state"][key]["stepwise_q01"].amin(0)
            stats["state"][key]["global_q99"] = stats["state"][key]["stepwise_q99"].amax(0)
            (
                stats["state"][key]["stepwise_mean"],
                stats["state"][key]["stepwise_std"],
                stats["state"][key]["global_mean"],
                stats["state"][key]["global_std"],
            ) = get_mean_std(state_mean[key], state_var[key])

        for meta in self.action_meta:
            key = meta["key"]
            stats["action"][key]["stepwise_min"] = torch.stack(action_min[key]).amin(0)
            stats["action"][key]["stepwise_max"] = torch.stack(action_max[key]).amax(0)
            stats["action"][key]["global_min"] = stats["action"][key]["stepwise_min"].amin(0)
            stats["action"][key]["global_max"] = stats["action"][key]["stepwise_max"].amax(0)
            stats["action"][key]["stepwise_q01"] = torch.stack(action_q01[key]).amin(0)
            stats["action"][key]["stepwise_q99"] = torch.stack(action_q99[key]).amax(0)
            stats["action"][key]["global_q01"] = stats["action"][key]["stepwise_q01"].amin(0)
            stats["action"][key]["global_q99"] = stats["action"][key]["stepwise_q99"].amax(0)
            (
                stats["action"][key]["stepwise_mean"],
                stats["action"][key]["stepwise_std"],
                stats["action"][key]["global_mean"],
                stats["action"][key]["global_std"],
            ) = get_mean_std(action_mean[key], action_var[key])

        return stats


def sliding_window_with_replication(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """
    Construct a sliding-window tensor from the input tensor x (shape: [N, D]).
    The output shape is [N, window_size, D].

    For each starting index i:
        out[i, j, :] =
            x[i + j, :]      if i + j < N
            x[-1, :]         otherwise (replicate the last row when out of bounds)

    Args:
        x (torch.Tensor): Input tensor of shape [N, D]
        window_size (int): Size of the sliding window

    Returns:
        torch.Tensor: Tensor of shape [N, window_size, D]
    """
    assert x.dim() == 2
    assert window_size > 0

    N, D = x.shape

    i_indices = torch.arange(N).unsqueeze(1)
    j_indices = torch.arange(window_size).unsqueeze(0)
    indices = i_indices + j_indices

    clamped_indices = torch.clamp(indices, min=0, max=N - 1)

    out = x[clamped_indices]

    return out
