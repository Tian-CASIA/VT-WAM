#!/usr/bin/env python3
"""Minimal VT-WAM robot client — adapt this to your robot stack (ROS / xArm / custom)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
    import requests
except ImportError as exc:
    raise SystemExit("Install requests: pip install requests") from exc


def fetch_health(host: str, port: int) -> dict:
    url = f"http://{host}:{port}/health"
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    return resp.json()


def request_action(
    host: str,
    port: int,
    *,
    wrist: np.ndarray,
    state: np.ndarray,
    instruction: str,
    tactile1_deform: np.ndarray,
    tactile2_deform: np.ndarray,
    inference_mode: str = "visual_cache",
) -> np.ndarray:
    payload = {
        "wrist": wrist.tolist(),
        "state": state.tolist(),
        "instruction": instruction,
        "tactile1_deform": tactile1_deform.tolist(),
        "tactile2_deform": tactile2_deform.tolist(),
        "inference_mode": inference_mode,
    }
    url = f"http://{host}:{port}/act"
    resp = requests.post(url, json=payload, timeout=600)
    if resp.status_code != 200:
        raise RuntimeError(f"server error {resp.status_code}: {resp.text}")
    data = resp.json()
    return np.asarray(data["action"], dtype=np.float32)


def _load_demo_from_dataset(task: str, episode: int = 0) -> dict[str, np.ndarray]:
    """Optional helper: read one frame from the local LeRobot dataset for smoke tests."""
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from hydra import compose, initialize
    from hydra.utils import instantiate
    from vtwam.utils.config_resolvers import register_default_resolvers

    register_default_resolvers()
    with initialize(config_path="../configs", version_base="1.3"):
        cfg = compose(config_name="train", overrides=[f"task={task}"])
    dataset = instantiate(cfg.data.train)
    sample = dataset[0]
    frame = sample["video"][:, 0].permute(1, 2, 0).numpy()
    wrist = np.clip((frame + 1.0) * 0.5 * 255.0, 0, 255).astype(np.uint8)
    state = sample["proprio"][0].numpy().astype(np.float32)
    td = sample["tactile_deform_volume"].numpy()
    t1 = td[0:3, 0, :35, :20].transpose(1, 2, 0).reshape(700, 3)
    t2 = td[3:6, 0, :35, :20].transpose(1, 2, 0).reshape(700, 3)
    return {
        "wrist": wrist,
        "state": state,
        "tactile1_deform": t1.astype(np.float32),
        "tactile2_deform": t2.astype(np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="VT-WAM robot client example")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8799)
    parser.add_argument("--instruction", default="Insert the 2-prong plug into the wall socket.")
    parser.add_argument("--inference-mode", default="visual_cache", choices=["visual_cache", "joint"])
    parser.add_argument("--demo-task", default=None, help="Load one local dataset frame, e.g. insert_plug")
    args = parser.parse_args()

    print("health:", json.dumps(fetch_health(args.host, args.port), indent=2))

    if args.demo_task:
        obs = _load_demo_from_dataset(args.demo_task)
        wrist, state, t1, t2 = obs["wrist"], obs["state"], obs["tactile1_deform"], obs["tactile2_deform"]
    else:
        wrist = np.zeros((128, 128, 3), dtype=np.uint8)
        state = np.zeros(7, dtype=np.float32)
        t1 = np.zeros((700, 3), dtype=np.float32)
        t2 = np.zeros((700, 3), dtype=np.float32)
        print("warning: using zero placeholders; pass --demo-task insert_plug or wire real sensors.")

    action = request_action(
        args.host,
        args.port,
        wrist=wrist,
        state=state,
        instruction=args.instruction,
        tactile1_deform=t1,
        tactile2_deform=t2,
        inference_mode=args.inference_mode,
    )
    print(f"action shape: {action.shape}")
    print(f"first step: {action[0].tolist()}")


if __name__ == "__main__":
    main()
